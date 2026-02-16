"""
Проект: Сегментация полей по спутниковым снимкам
Модели: U-Net, DeepLabV3+, SegFormer
Данные: EuroSAT (упрощенная версия)
Задача: Семантическая сегментация (поле/дорога/лес/вода)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, Model
import warnings
warnings.filterwarnings('ignore')

# ====================== ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ДАННЫХ ======================

class DataGenerator:
    def __init__(self, img_size=64, num_classes=4):
        self.img_size = img_size
        self.num_classes = num_classes
        self.class_names = ['поле', 'дорога', 'лес', 'вода']
        np.random.seed(42)
    
    def generate_sample(self):
        """Генерация одного изображения и маски"""
        img = np.zeros((self.img_size, self.img_size, 3))
        mask = np.zeros((self.img_size, self.img_size))
        
        # Случайный выбор типа ландшафта
        landscape_type = np.random.choice(['agricultural', 'forest', 'mixed'])
        
        if landscape_type == 'agricultural':
            # Поля (прямоугольные участки)
            num_fields = np.random.randint(3, 7)
            for _ in range(num_fields):
                x = np.random.randint(0, self.img_size-20)
                y = np.random.randint(0, self.img_size-20)
                w = np.random.randint(15, 30)
                h = np.random.randint(15, 30)
                
                # Цвет поля (зеленый/коричневый оттенок)
                color = [120 + np.random.randint(-20, 20), 
                        150 + np.random.randint(-20, 20), 
                        80 + np.random.randint(-20, 20)]
                
                img[y:y+h, x:x+w] = color
                mask[y:y+h, x:x+w] = 0  # поле
            
            # Дороги (линии)
            num_roads = np.random.randint(1, 3)
            for _ in range(num_roads):
                if np.random.random() > 0.5:
                    # Горизонтальная дорога
                    y = np.random.randint(5, self.img_size-5)
                    img[y-2:y+2, :] = [100, 100, 100]
                    mask[y-2:y+2, :] = 1  # дорога
                else:
                    # Вертикальная дорога
                    x = np.random.randint(5, self.img_size-5)
                    img[:, x-2:x+2] = [100, 100, 100]
                    mask[:, x-2:x+2] = 1  # дорога
        
        elif landscape_type == 'forest':
            # Лес (текстура из деревьев)
            for i in range(0, self.img_size, 5):
                for j in range(0, self.img_size, 5):
                    size = np.random.randint(3, 7)
                    color = [50 + np.random.randint(-20, 20),
                            100 + np.random.randint(-20, 20),
                            50 + np.random.randint(-20, 20)]
                    img[i:i+size, j:j+size] = color
                    mask[i:i+size, j:j+size] = 2  # лес
        
        else:  # mixed
            # Лесная зона
            forest_region = self.img_size // 2
            img[:forest_region, :] = [60, 110, 60]
            mask[:forest_region, :] = 2
            
            # Полевая зона
            img[forest_region:, :] = [130, 160, 90]
            mask[forest_region:, :] = 0
            
            # Река/вода
            river_x = self.img_size // 3
            img[:, river_x-3:river_x+3] = [30, 80, 150]
            mask[:, river_x-3:river_x+3] = 3  # вода
            
            # Дорога вдоль реки
            img[:, river_x-8:river_x-5] = [90, 90, 90]
            mask[:, river_x-8:river_x-5] = 1
        
        # Добавляем шум
        img += np.random.normal(0, 5, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        
        return img, mask
    
    def create_dataset(self, num_samples=200):
        """Создание датасета"""
        images = []
        masks = []
        
        print(f"Генерация {num_samples} изображений...")
        for i in range(num_samples):
            img, mask = self.generate_sample()
            images.append(img)
            masks.append(mask)
            
            if (i+1) % 50 == 0:
                print(f"  Сгенерировано {i+1}/{num_samples}")
        
        return np.array(images), np.array(masks)


# ====================== ПРЕДОБРАБОТКА ======================

class Preprocessor:
    def __init__(self, img_size=64, num_classes=4):
        self.img_size = img_size
        self.num_classes = num_classes
    
    def normalize(self, images):
        """Нормализация изображений"""
        return images.astype(np.float32) / 255.0
    
    def to_categorical(self, masks):
        """Преобразование масок в one-hot encoding"""
        masks_cat = np.zeros((*masks.shape, self.num_classes))
        for i in range(self.num_classes):
            masks_cat[..., i] = (masks == i).astype(np.float32)
        return masks_cat
    
    def prepare_data(self, images, masks):
        """Полная подготовка данных"""
        # Нормализация изображений
        images_norm = self.normalize(images)
        
        # One-hot маски
        masks_cat = self.to_categorical(masks)
        
        return images_norm, masks_cat
    
    def split_data(self, images, masks, test_size=0.2):
        """Разделение на train/test"""
        X_train, X_test, y_train, y_test = train_test_split(
            images, masks, test_size=test_size, random_state=42
        )
        return (X_train, y_train), (X_test, y_test)


# ====================== МОДЕЛИ ======================

def unet_model(input_shape=(64, 64, 3), num_classes=4):
    """U-Net архитектура"""
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    conv1 = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
    conv1 = layers.Conv2D(32, 3, activation='relu', padding='same')(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    
    conv2 = layers.Conv2D(64, 3, activation='relu', padding='same')(pool1)
    conv2 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    
    conv3 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool2)
    conv3 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)
    
    # Bridge
    conv4 = layers.Conv2D(256, 3, activation='relu', padding='same')(pool3)
    conv4 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv4)
    
    # Decoder
    up5 = layers.UpSampling2D(size=(2, 2))(conv4)
    up5 = layers.concatenate([up5, conv3], axis=-1)
    conv5 = layers.Conv2D(128, 3, activation='relu', padding='same')(up5)
    conv5 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv5)
    
    up6 = layers.UpSampling2D(size=(2, 2))(conv5)
    up6 = layers.concatenate([up6, conv2], axis=-1)
    conv6 = layers.Conv2D(64, 3, activation='relu', padding='same')(up6)
    conv6 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv6)
    
    up7 = layers.UpSampling2D(size=(2, 2))(conv6)
    up7 = layers.concatenate([up7, conv1], axis=-1)
    conv7 = layers.Conv2D(32, 3, activation='relu', padding='same')(up7)
    conv7 = layers.Conv2D(32, 3, activation='relu', padding='same')(conv7)
    
    # Output
    outputs = layers.Conv2D(num_classes, 1, activation='softmax')(conv7)
    
    return Model(inputs, outputs)

def deeplab_model(input_shape=(64, 64, 3), num_classes=4):
    """DeepLabV3+ упрощенная версия"""
    inputs = layers.Input(shape=input_shape)
    
    # Backbone (упрощенный)
    x = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(inputs)
    x = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(x)
    x = layers.Conv2D(256, 3, strides=2, padding='same', activation='relu')(x)
    
    # ASPP (Atrous Spatial Pyramid Pooling)
    # Параллельные свертки с разными коэффициентами расширения
    aspp1 = layers.Conv2D(128, 1, padding='same', activation='relu')(x)
    aspp2 = layers.Conv2D(128, 3, padding='same', dilation_rate=2, activation='relu')(x)
    aspp3 = layers.Conv2D(128, 3, padding='same', dilation_rate=4, activation='relu')(x)
    
    # Объединение
    concat = layers.Concatenate()([aspp1, aspp2, aspp3])
    
    # Восстановление размера
    x = layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(concat)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
    
    # Выходной слой
    outputs = layers.Conv2D(num_classes, 1, activation='softmax')(x)
    
    return Model(inputs, outputs)

def segformer_model(input_shape=(64, 64, 3), num_classes=4):
    """SegFormer упрощенная версия"""
    inputs = layers.Input(shape=input_shape)
    
    # Hierarchical Transformer encoder (упрощенно)
    # Уровень 1
    x1 = layers.Conv2D(32, 7, strides=4, padding='same', activation='relu')(inputs)
    x1 = layers.LayerNormalization()(x1)
    
    # Уровень 2
    x2 = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x1)
    x2 = layers.LayerNormalization()(x2)
    
    # Уровень 3
    x3 = layers.Conv2D(128, 3, strides=2, padding='same', activation='relu')(x2)
    x3 = layers.LayerNormalization()(x3)
    
    # Overlap Patch Merging (упрощенно)
    x3_up = layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(x3)
    x2_up = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x2)
    
    # MLP decoder
    concat = layers.Concatenate()([x3_up, x2_up, x1])
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(concat)
    x = layers.Dropout(0.1)(x)
    
    # Выходной слой
    outputs = layers.Conv2D(num_classes, 1, activation='softmax')(x)
    
    return Model(inputs, outputs)


# ====================== МЕТРИКИ ======================

def iou_score(y_true, y_pred, num_classes=4, smooth=1e-6):
    """Intersection over Union метрика"""
    iou_list = []
    y_pred = tf.argmax(y_pred, axis=-1)
    y_true = tf.argmax(y_true, axis=-1)
    
    for cls in range(num_classes):
        y_true_cls = tf.cast(tf.equal(y_true, cls), tf.float32)
        y_pred_cls = tf.cast(tf.equal(y_pred, cls), tf.float32)
        
        intersection = tf.reduce_sum(y_true_cls * y_pred_cls)
        union = tf.reduce_sum(y_true_cls) + tf.reduce_sum(y_pred_cls) - intersection
        
        iou = (intersection + smooth) / (union + smooth)
        iou_list.append(iou)
    
    return tf.reduce_mean(iou_list)

def dice_coefficient(y_true, y_pred, num_classes=4, smooth=1e-6):
    """Dice coefficient метрика"""
    dice_list = []
    y_pred = tf.argmax(y_pred, axis=-1)
    y_true = tf.argmax(y_true, axis=-1)
    
    for cls in range(num_classes):
        y_true_cls = tf.cast(tf.equal(y_true, cls), tf.float32)
        y_pred_cls = tf.cast(tf.equal(y_pred, cls), tf.float32)
        
        intersection = tf.reduce_sum(y_true_cls * y_pred_cls)
        dice = (2. * intersection + smooth) / (tf.reduce_sum(y_true_cls) + tf.reduce_sum(y_pred_cls) + smooth)
        dice_list.append(dice)
    
    return tf.reduce_mean(dice_list)


# ====================== ОБУЧЕНИЕ И ОЦЕНКА ======================

class Trainer:
    def __init__(self, model, name):
        self.model = model
        self.name = name
        self.history = None
    
    def train(self, X_train, y_train, X_test, y_test, epochs=20):
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy', iou_score, dice_coefficient]
        )
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=8,
            callbacks=callbacks,
            verbose=0
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        results = self.model.evaluate(X_test, y_test, verbose=0)
        return {
            'loss': results[0],
            'accuracy': results[1],
            'iou': results[2],
            'dice': results[3]
        }
    
    def predict(self, X):
        return self.model.predict(X, verbose=0)


# ====================== ВИЗУАЛИЗАЦИЯ ======================

class Visualizer:
    def __init__(self, class_names=['поле', 'дорога', 'лес', 'вода']):
        self.class_names = class_names
        self.colors = [[0, 255, 0], [128, 128, 128], [0, 128, 0], [0, 0, 255]]
    
    def decode_mask(self, mask):
        """Преобразование one-hot маски в цветное изображение"""
        h, w = mask.shape[:2]
        if len(mask.shape) == 3 and mask.shape[-1] == 4:
            mask = np.argmax(mask, axis=-1)
        
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for i, color in enumerate(self.colors):
            rgb[mask == i] = color
        return rgb
    
    def plot_results(self, images, true_masks, pred_masks, num_samples=3):
        """Визуализация результатов"""
        fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))
        
        for i in range(num_samples):
            # Оригинал
            axes[i, 0].imshow(images[i])
            axes[i, 0].set_title('Оригинал')
            axes[i, 0].axis('off')
            
            # Истинная маска
            true_rgb = self.decode_mask(true_masks[i])
            axes[i, 1].imshow(true_rgb)
            axes[i, 1].set_title('Истинная маска')
            axes[i, 1].axis('off')
            
            # Предсказанная маска
            pred_rgb = self.decode_mask(pred_masks[i])
            axes[i, 2].imshow(pred_rgb)
            axes[i, 2].set_title('Предсказание')
            axes[i, 2].axis('off')
            
            # Разница
            diff = np.abs(np.argmax(true_masks[i], axis=-1) - 
                         np.argmax(pred_masks[i], axis=-1))
            axes[i, 3].imshow(diff, cmap='Reds')
            axes[i, 3].set_title('Ошибки сегментации')
            axes[i, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig('segmentation_results.png', dpi=150)
        plt.show()
    
    def plot_training_history(self, histories):
        """Графики обучения для всех моделей"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        metrics = ['loss', 'accuracy', 'iou_score', 'dice_coefficient']
        titles = ['Потери', 'Точность', 'IoU', 'Dice Coefficient']
        
        for idx, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[idx // 2, idx % 2]
            
            for name, history in histories.items():
                ax.plot(history.history[metric], label=f'{name} (train)')
                ax.plot(history.history[f'val_{metric}'], '--', label=f'{name} (val)')
            
            ax.set_title(title)
            ax.set_xlabel('Эпоха')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150)
        plt.show()
    
    def plot_comparison(self, results):
        """Сравнение моделей"""
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        
        models = list(results.keys())
        ious = [results[m]['iou'] for m in models]
        dices = [results[m]['dice'] for m in models]
        accs = [results[m]['accuracy'] for m in models]
        
        x = np.arange(len(models))
        width = 0.25
        
        ax[0].bar(x - width, accs, width, label='Accuracy', color='blue')
        ax[0].bar(x, ious, width, label='IoU', color='green')
        ax[0].bar(x + width, dices, width, label='Dice', color='red')
        ax[0].set_xticks(x)
        ax[0].set_xticklabels(models)
        ax[0].set_ylabel('Метрика')
        ax[0].set_title('Сравнение моделей')
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)
        
        # Добавляем значения
        for i, (model, acc, iou, dice) in enumerate(zip(models, accs, ious, dices)):
            ax[1].bar([i], [iou], label=model)
        ax[1].set_xticks(x)
        ax[1].set_xticklabels(models)
        ax[1].set_ylabel('IoU')
        ax[1].set_title('IoU по моделям')
        ax[1].grid(True, alpha=0.3)
        
        ax[2].bar(models, dices, color=['blue', 'green', 'red'])
        ax[2].set_ylabel('Dice')
        ax[2].set_title('Dice по моделям')
        ax[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=150)
        plt.show()


# ====================== ОСНОВНАЯ ПРОГРАММА ======================

def main():
    print("="*70)
    print("СЕГМЕНТАЦИЯ ПОЛЕЙ ПО СПУТНИКОВЫМ СНИМКАМ")
    print("="*70)
    print("Модели: U-Net | DeepLabV3+ | SegFormer")
    print("Классы: поле | дорога | лес | вода")
    print("="*70)
    
    # 1. Генерация данных
    print("\n1. ГЕНЕРАЦИЯ ДАННЫХ")
    print("-"*50)
    
    data_gen = DataGenerator(img_size=64, num_classes=4)
    images, masks = data_gen.create_dataset(num_samples=300)
    print(f"\nРазмер датасета:")
    print(f"  Изображения: {images.shape}")
    print(f"  Маски: {masks.shape}")
    
    # 2. Предобработка
    print("\n2. ПРЕДОБРАБОТКА ДАННЫХ")
    print("-"*50)
    
    preproc = Preprocessor(img_size=64, num_classes=4)
    images_norm, masks_cat = preproc.prepare_data(images, masks)
    (X_train, y_train), (X_test, y_test) = preproc.split_data(images_norm, masks_cat)
    
    print(f"  Train: {X_train.shape}, {y_train.shape}")
    print(f"  Test:  {X_test.shape}, {y_test.shape}")
    
    # 3. Создание моделей
    print("\n3. СОЗДАНИЕ МОДЕЛЕЙ")
    print("-"*50)
    
    models = {
        'U-Net': unet_model((64, 64, 3), 4),
        'DeepLab': deeplab_model((64, 64, 3), 4),
        'SegFormer': segformer_model((64, 64, 3), 4)
    }
    
    for name, model in models.items():
        print(f"  {name}: {model.count_params():,} параметров")
    
    # 4. Обучение
    print("\n4. ОБУЧЕНИЕ МОДЕЛЕЙ")
    print("-"*50)
    
    trainers = {}
    histories = {}
    results = {}
    
    for name, model in models.items():
        print(f"\n  {name}:")
        trainer = Trainer(model, name)
        history = trainer.train(X_train, y_train, X_test, y_test, epochs=25)
        trainers[name] = trainer
        histories[name] = history
        
        # Оценка
        metrics = trainer.evaluate(X_test, y_test)
        results[name] = metrics
        
        print(f"    IoU:   {metrics['iou']:.4f}")
        print(f"    Dice:  {metrics['dice']:.4f}")
        print(f"    Acc:   {metrics['accuracy']:.4f}")
    
    # 5. Визуализация результатов
    print("\n5. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
    print("-"*50)
    
    vis = Visualizer()
    
    # История обучения
    vis.plot_training_history(histories)
    
    # Сравнение моделей
    vis.plot_comparison(results)
    
    # Примеры сегментации для лучшей модели
    best_model_name = max(results, key=lambda x: results[x]['iou'])
    print(f"\nЛучшая модель: {best_model_name} (IoU = {results[best_model_name]['iou']:.4f})")
    
    # Предсказания
    pred_masks = trainers[best_model_name].predict(X_test[:5])
    vis.plot_results(X_test[:5], y_test[:5], pred_masks[:5])
    
    # 6. Итоговые результаты
    print("\n6. ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("="*70)
    print(f"{'Модель':12} {'IoU':8} {'Dice':8} {'Accuracy':10}")
    print("-"*70)
    
    for name, metrics in results.items():
        star = " *" if name == best_model_name else ""
        print(f"{name:12} {metrics['iou']:.4f}   {metrics['dice']:.4f}   {metrics['accuracy']:.4f}{star}")
    
    print("\n" + "="*70)
    print("ПРОЕКТ ВЫПОЛНЕН УСПЕШНО!")
    print("="*70)
    print("\nСохраненные файлы:")
    print("  - training_history.png     - графики обучения")
    print("  - model_comparison.png     - сравнение моделей")
    print("  - segmentation_results.png - примеры сегментации")

if __name__ == "__main__":
    main()
