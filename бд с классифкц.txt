import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO
import os
import threading
import time
from collections import defaultdict

CONFIDENCE_THRESHOLD = 0.25
IMG_SIZE = 1280
USE_CONTRAST_ENHANCE = True

# Полный список классов COCO с фокусом на транспорт
VEHICLE_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light"
}

# Группировка для категорий
VEHICLE_CATEGORIES = {
    "легковой": [2],  # car
    "грузовой": [7],  # truck
    "автобус": [5],   # bus
    "мотоцикл": [3],  # motorcycle
    "велосипед": [1], # bicycle
    "другой": [0, 4, 6, 8, 9]  # остальные
}

# Обратное отображение: id класса -> категория
CLASS_TO_CATEGORY = {}
for category, class_ids in VEHICLE_CATEGORIES.items():
    for class_id in class_ids:
        CLASS_TO_CATEGORY[class_id] = category

print("Загрузка моделей YOLO...")
# Загружаем три разные модели для сравнения
model_nano = YOLO("yolov8n.pt")    # Самая быстрая, но менее точная
model_small = YOLO("yolov8s.pt")   # Средняя скорость и точность
model_medium = YOLO("yolov8m.pt")  # Медленнее, но точнее
print("Все модели загружены!")

def enhance_contrast(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def detect_vehicles_yolo(image_bgr, model, model_name, conf_thresh=0.25):
    """Детекция транспортных средств с использованием YOLO модели"""
    try:
        start_time = time.time()  
        
        if USE_CONTRAST_ENHANCE:
            input_img = enhance_contrast(image_bgr)
        else:
            input_img = image_bgr

        results = model(input_img, conf=conf_thresh, imgsz=IMG_SIZE, verbose=False)
        annotated_img = image_bgr.copy()
        total_count = 0
        confidences = []
        category_counts = defaultdict(int)
        detected_vehicles = []  # Для хранения информации о каждом обнаруженном ТС

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls.item())
                if cls_id not in VEHICLE_CLASSES:
                    continue

                total_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf.item())
                confidences.append(conf)
                
                # Определяем категорию
                vehicle_type = VEHICLE_CLASSES[cls_id]
                category = CLASS_TO_CATEGORY.get(cls_id, "другой")
                category_counts[category] += 1
                
                # Разные цвета для разных категорий
                color_map = {
                    "легковой": (0, 255, 0),      # Зеленый
                    "грузовой": (255, 0, 0),      # Синий
                    "автобус": (0, 165, 255),     # Оранжевый
                    "мотоцикл": (255, 255, 0),    # Голубой
                    "велосипед": (255, 0, 255),   # Розовый
                    "другой": (128, 128, 128)     # Серый
                }
                
                # Разные цвета для разных моделей (если нужно сохранить старую логику)
                if "nano" in model_name.lower():
                    color = (0, 255, 0)  # Зеленый для nano
                elif "small" in model_name.lower():
                    color = (0, 165, 255)  # Оранжевый для small
                else:
                    color = (255, 0, 0)  # Синий для medium
                
                # Или используем цвет по категории (закомментируйте/раскомментируйте по необходимости)
                color = color_map.get(category, (128, 128, 128))
                
                # Рисуем рамку
                cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
                
                # Добавляем текст с типом транспорта и уверенностью
                label = f"{vehicle_type}: {conf:.2f}"
                cv2.putText(annotated_img, label, (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Сохраняем информацию о ТС
                detected_vehicles.append({
                    'bbox': (x1, y1, x2, y2),
                    'class_id': cls_id,
                    'class_name': vehicle_type,
                    'category': category,
                    'confidence': conf
                })
        
        processing_time = time.time() - start_time
        
        # Вычисляем среднюю уверенность
        avg_confidence = np.mean(confidences) if confidences else 0
        
        return annotated_img, total_count, processing_time, avg_confidence, model_name, category_counts, detected_vehicles

    except Exception as e:
        print(f"Ошибка в модели {model_name}: {e}")
        return image_bgr, 0, 0, 0, model_name, defaultdict(int), []

def detect_vehicles_all_models(image_bgr, conf_thresh=0.25):
    """Детекция всеми тремя моделями"""
    results = []
    
    # Детекция с каждой моделью
    results.append(detect_vehicles_yolo(image_bgr, model_nano, "YOLOv8 Nano", conf_thresh))
    results.append(detect_vehicles_yolo(image_bgr, model_small, "YOLOv8 Small", conf_thresh))
    results.append(detect_vehicles_yolo(image_bgr, model_medium, "YOLOv8 Medium", conf_thresh))
    
    return results

def resize_image_keep_ratio(img, max_width, max_height):
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h))

def cv2_to_pil_image(cv2_img):
    rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

class VehicleDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Сравнение моделей обнаружения транспортных средств")
        self.root.geometry("1600x1000")
        self.root.configure(bg="#f0f2f5")

        self.conf_thresh_var = tk.DoubleVar(value=CONFIDENCE_THRESHOLD)
        self.original_image_full = None
        self.results = []  # Для хранения результатов всех моделей
        self.image_path = None
        self.current_model_index = 0  # Индекс текущей отображаемой модели

        self.setup_ui()

    def setup_ui(self):
        # Заголовок
        title_frame = tk.Frame(self.root, bg="#f0f2f5")
        title_frame.pack(pady=10)

        tk.Label(
            title_frame, text="Сравнение моделей YOLO для обнаружения ТС",
            font=("Arial", 18, "bold"), bg="#f0f2f5", fg="#2c3e50"
        ).pack(side=tk.LEFT, padx=(0, 10))

        # Панель управления
        control_frame = tk.Frame(self.root, bg="#f0f2f5")
        control_frame.pack(pady=5)

        self.btn_load = tk.Button(
            control_frame, text="Загрузить изображение", command=self.load_file,
            bg="#131313", fg="white", font=("Arial", 11), padx=15, pady=6
        )
        self.btn_load.pack(side=tk.LEFT, padx=5)

        self.btn_detect = tk.Button(
            control_frame, text="Сравнить все модели", command=self.start_detection,
            bg="#131313", fg="white", font=("Arial", 11), padx=15, pady=6,
            state=tk.DISABLED
        )
        self.btn_detect.pack(side=tk.LEFT, padx=5)

        self.btn_prev = tk.Button(
            control_frame, text="← Предыдущая модель", command=self.show_prev_model,
            bg="#95a5a6", fg="white", font=("Arial", 11), padx=10, pady=6,
            state=tk.DISABLED
        )
        self.btn_prev.pack(side=tk.LEFT, padx=5)

        self.btn_next = tk.Button(
            control_frame, text="Следующая модель →", command=self.show_next_model,
            bg="#95a5a6", fg="white", font=("Arial", 11), padx=10, pady=6,
            state=tk.DISABLED
        )
        self.btn_next.pack(side=tk.LEFT, padx=5)

        self.btn_save = tk.Button(
            control_frame, text="Сохранить все", command=self.save_all_results,
            bg="#131313", fg="white", font=("Arial", 11), padx=15, pady=6,
            state=tk.DISABLED
        )
        self.btn_save.pack(side=tk.LEFT, padx=5)

        self.btn_settings = tk.Button(
            control_frame, text="Настройки", command=self.open_settings,
            bg="#131313", fg="white", font=("Arial", 11), padx=15, pady=6
        )
        self.btn_settings.pack(side=tk.LEFT, padx=5)

        # Панель статистики
        self.stats_frame = tk.Frame(self.root, bg="#f0f2f5")
        self.stats_frame.pack(pady=5, fill=tk.X, padx=20)
        
        # Левая часть - информация о файле
        self.info_label = tk.Label(
            self.stats_frame, text="Загрузите изображение", font=("Arial", 12),
            bg="#f0f2f5", fg="#7f8c8d", width=40
        )
        self.info_label.pack(side=tk.LEFT, padx=(0, 20))
        
        # Центральная часть - информация о текущей модели
        self.model_info_label = tk.Label(
            self.stats_frame, text="Модель: -", font=("Arial", 12, "bold"),
            bg="#f0f2f5", fg="#2c3e50"
        )
        self.model_info_label.pack(side=tk.LEFT, padx=20)
        
        # Правая часть - производительность
        self.performance_label = tk.Label(
            self.stats_frame, text="Время: - | ТС: - | Уверенность: -", 
            font=("Arial", 10), bg="#f0f2f5", fg="#3498db"
        )
        self.performance_label.pack(side=tk.RIGHT)

        # Фрейм для сравнения
        compare_frame = tk.Frame(self.root, bg="#f0f2f5")
        compare_frame.pack(pady=10, fill=tk.BOTH, expand=True, padx=20)

        # Оригинальное изображение
        orig_frame = tk.Frame(compare_frame, bg="white", relief="ridge", bd=2)
        orig_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        tk.Label(orig_frame, text="ОРИГИНАЛ", font=("Arial", 12, "bold"),
                bg="white", fg="#2c3e50").pack(pady=5)
        
        self.canvas_orig = tk.Canvas(orig_frame, bg="white")
        self.canvas_orig.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Обработанное изображение
        proc_frame = tk.Frame(compare_frame, bg="white", relief="ridge", bd=2)
        proc_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        self.proc_title = tk.Label(proc_frame, text="РЕЗУЛЬТАТ", font=("Arial", 12, "bold"),
                                  bg="white", fg="#2c3e50")
        self.proc_title.pack(pady=5)
        
        self.canvas_proc = tk.Canvas(proc_frame, bg="white")
        self.canvas_proc.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Фрейм для статистики по категориям
        self.category_frame = tk.Frame(self.root, bg="#f0f2f5")
        self.category_frame.pack(pady=5, fill=tk.X, padx=20)
        
        # Инициализируем метки для статистики
        self.category_labels = {}
        categories = ["легковой", "грузовой", "автобус", "мотоцикл", "велосипед", "другой", "всего"]
        
        for i, category in enumerate(categories):
            frame = tk.Frame(self.category_frame, bg="#f0f2f5")
            frame.pack(side=tk.LEFT, padx=10)
            
            tk.Label(frame, text=category.capitalize(), font=("Arial", 10, "bold"),
                    bg="#f0f2f5").pack()
            
            label = tk.Label(frame, text="0", font=("Arial", 12),
                           bg="#f0f2f5", fg="#2c3e50")
            label.pack()
            self.category_labels[category] = label

        # Таблица сравнения
        table_frame = tk.Frame(self.root, bg="#f0f2f5")
        table_frame.pack(pady=10, fill=tk.X, padx=20)

        tk.Label(table_frame, text="Сравнение моделей", font=("Arial", 14, "bold"),
                bg="#f0f2f5", fg="#2c3e50").pack(pady=(0, 10))

        # Создаем таблицу
        columns = ("Модель", "ТС найдено", "Время (сек)", "Средняя уверенность", "Цвет рамки")
        self.comparison_table = ttk.Treeview(table_frame, columns=columns, show="headings", height=3)
        
        for col in columns:
            self.comparison_table.heading(col, text=col)
            self.comparison_table.column(col, width=150, anchor="center")
        
        self.comparison_table.pack(fill=tk.X)

        # Цветовая легенда (для категорий)
        legend_frame = tk.Frame(self.root, bg="#f0f2f5")
        legend_frame.pack(pady=5, padx=20)
        
        tk.Label(legend_frame, text="Цвета рамок по категориям:", font=("Arial", 10),
                bg="#f0f2f5").pack(side=tk.LEFT, padx=(0, 10))
        
        colors = [
            ("Легковой", "#00FF00"),
            ("Грузовой", "#0000FF"),
            ("Автобус", "#FFA500"),
            ("Мотоцикл", "#FFFF00"),
            ("Велосипед", "#FF00FF"),
            ("Другой", "#808080")
        ]
        
        for category, color in colors:
            color_frame = tk.Frame(legend_frame, bg=color, width=20, height=20)
            color_frame.pack(side=tk.LEFT, padx=(10, 5))
            color_frame.pack_propagate(False)
            
            tk.Label(legend_frame, text=category, font=("Arial", 9),
                    bg="#f0f2f5").pack(side=tk.LEFT, padx=(0, 15))

    def update_category_stats(self, category_counts, total_count):
        """Обновляет статистику по категориям"""
        for category in self.category_labels:
            if category == "всего":
                self.category_labels[category].config(text=str(total_count))
            else:
                count = category_counts.get(category, 0)
                self.category_labels[category].config(text=str(count))

    def load_file(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp"),
                ("Все файлы", "*.*")
            ]
        )
        if not path:
            return

        self.image_path = path

        try:
            img_bgr = cv2.imread(path)
            if img_bgr is None:
                raise Exception("Не удалось прочитать изображение")

            self.original_image_full = img_bgr
            preview = resize_image_keep_ratio(img_bgr, 600, 400)
            pil_img = cv2_to_pil_image(preview)
            self.tk_orig = ImageTk.PhotoImage(pil_img)

            self.canvas_orig.delete("all")
            self.canvas_orig.create_image(0, 0, anchor=tk.NW, image=self.tk_orig)
            
            # Очищаем результаты предыдущей обработки
            self.canvas_proc.delete("all")
            self.results = []
            self.current_model_index = 0
            
            # Сбрасываем статистику
            for label in self.category_labels.values():
                label.config(text="0")
            
            self.btn_detect.config(state=tk.NORMAL)
            self.btn_save.config(state=tk.DISABLED)
            self.btn_prev.config(state=tk.DISABLED)
            self.btn_next.config(state=tk.DISABLED)
            self.info_label.config(text=f"Загружено: {os.path.basename(path)}")
            self.model_info_label.config(text="Модель: -")
            self.performance_label.config(text="Время: - | ТС: - | Уверенность: -")
            
            # Очищаем таблицу
            for item in self.comparison_table.get_children():
                self.comparison_table.delete(item)

        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить:\n{e}")

    def start_detection(self):
        if self.image_path is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение!")
            return

        self.btn_detect.config(state=tk.DISABLED)
        self.btn_load.config(state=tk.DISABLED)
        self.info_label.config(text="Обработка тремя моделями...")
        self.performance_label.config(text="Производительность: вычисляется...")
        
        # Сбрасываем статистику
        for label in self.category_labels.values():
            label.config(text="0")
            
        self.root.update_idletasks()

        thread = threading.Thread(target=self.run_detection_thread)
        thread.start()

    def run_detection_thread(self):
        try:
            conf = self.conf_thresh_var.get()

            # Детекция всеми моделями
            self.results = detect_vehicles_all_models(
                self.original_image_full,
                conf_thresh=conf
            )
            
            self.root.after(0, self.update_gui_after_detection)

        except Exception as e:
            self.root.after(0, messagebox.showerror, "Ошибка", f"Ошибка обработки:\n{e}")
            self.root.after(0, self.enable_buttons)

    def update_gui_after_detection(self):
        # Обновляем таблицу сравнения
        self.update_comparison_table()
        
        # Показываем первую модель
        self.show_model_result(0)
        
        self.btn_save.config(state=tk.NORMAL)
        self.btn_prev.config(state=tk.NORMAL)
        self.btn_next.config(state=tk.NORMAL)
        self.enable_buttons()

    def update_comparison_table(self):
        """Обновляет таблицу сравнения моделей"""
        for item in self.comparison_table.get_children():
            self.comparison_table.delete(item)
        
        model_colors = {
            "YOLOv8 Nano": "Зеленый",
            "YOLOv8 Small": "Оранжевый", 
            "YOLOv8 Medium": "Синий"
        }
        
        for result in self.results:
            annotated_img, count, processing_time, avg_confidence, model_name, category_counts, _ = result
            self.comparison_table.insert("", "end", values=(
                model_name,
                count,
                f"{processing_time:.3f}",
                f"{avg_confidence:.3f}" if avg_confidence > 0 else "0.000",
                model_colors.get(model_name, "-")
            ))

    def show_model_result(self, index):
        """Показывает результат конкретной модели"""
        if not self.results or index < 0 or index >= len(self.results):
            return
            
        self.current_model_index = index
        result = self.results[index]
        annotated_img, count, processing_time, avg_confidence, model_name, category_counts, detected_vehicles = result
        
        # Обновляем обработанное изображение
        preview = resize_image_keep_ratio(annotated_img, 600, 400)
        pil_img = cv2_to_pil_image(preview)
        self.tk_proc = ImageTk.PhotoImage(pil_img)

        self.canvas_proc.delete("all")
        self.canvas_proc.create_image(0, 0, anchor=tk.NW, image=self.tk_proc)
        
        # Обновляем информацию
        self.model_info_label.config(text=f"Модель: {model_name}")
        self.proc_title.config(text=f"РЕЗУЛЬТАТ ({model_name})")
        
        # Обновляем статистику по категориям
        self.update_category_stats(category_counts, count)
        
        conf_text = f"{avg_confidence:.3f}" if avg_confidence > 0 else "-"
        self.performance_label.config(
            text=f"Время: {processing_time:.3f} сек | ТС: {count} | Уверенность: {conf_text}"
        )
        
        # Подсвечиваем текущую строку в таблице
        for item in self.comparison_table.selection():
            self.comparison_table.selection_remove(item)
        
        children = self.comparison_table.get_children()
        if index < len(children):
            self.comparison_table.selection_add(children[index])
            self.comparison_table.focus(children[index])
            self.comparison_table.see(children[index])

    def show_next_model(self):
        if self.results:
            next_index = (self.current_model_index + 1) % len(self.results)
            self.show_model_result(next_index)

    def show_prev_model(self):
        if self.results:
            prev_index = (self.current_model_index - 1) % len(self.results)
            self.show_model_result(prev_index)

    def enable_buttons(self):
        self.btn_detect.config(state=tk.NORMAL)
        self.btn_load.config(state=tk.NORMAL)

    def save_all_results(self):
        if not self.results:
            messagebox.showwarning("Внимание", "Нет результатов для сохранения!")
            return

        # Создаем папку для результатов
        base_name = os.path.splitext(os.path.basename(self.image_path))[0]
        result_dir = f"results_{base_name}_{time.strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(result_dir, exist_ok=True)
        
        try:
            # Сохраняем оригинал
            cv2.imwrite(os.path.join(result_dir, "original.jpg"), self.original_image_full)
            
            # Сохраняем результаты каждой модели
            for result in self.results:
                annotated_img, count, processing_time, avg_confidence, model_name, category_counts, detected_vehicles = result
                model_simple = model_name.replace(" ", "_").replace("YOLOv8_", "")
                filename = f"{model_simple}_{count}_vehicles_{processing_time:.2f}s.jpg"
                cv2.imwrite(os.path.join(result_dir, filename), annotated_img)
            
            # Сохраняем детализированную статистику
            with open(os.path.join(result_dir, "detailed_summary.txt"), "w", encoding="utf-8") as f:
                f.write(f"Детальный отчет по обнаружению транспорта\n")
                f.write(f"Файл: {self.image_path}\n")
                f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Порог уверенности: {self.conf_thresh_var.get()}\n")
                f.write("="*70 + "\n\n")
                
                for i, result in enumerate(self.results):
                    annotated_img, count, processing_time, avg_confidence, model_name, category_counts, detected_vehicles = result
                    
                    f.write(f"\nМодель: {model_name}\n")
                    f.write(f"Всего ТС: {count}\n")
                    f.write(f"Время обработки: {processing_time:.3f} сек\n")
                    f.write(f"Средняя уверенность: {avg_confidence:.3f}\n")
                    f.write("Статистика по категориям:\n")
                    
                    for category in sorted(category_counts.keys()):
                        f.write(f"  {category}: {category_counts[category]}\n")
                    
                    f.write("\nДетали обнаруженных ТС:\n")
                    for j, vehicle in enumerate(detected_vehicles, 1):
                        f.write(f"  {j}. {vehicle['class_name']} ({vehicle['category']}): ")
                        f.write(f"уверенность={vehicle['confidence']:.3f}, ")
                        f.write(f"bbox={vehicle['bbox']}\n")
                    
                    f.write("-"*70 + "\n")
            
            # Сохраняем сводную таблицу
            with open(os.path.join(result_dir, "summary.txt"), "w", encoding="utf-8") as f:
                f.write(f"Сравнение моделей YOLO\n")
                f.write(f"Файл: {self.image_path}\n")
                f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Порог уверенности: {self.conf_thresh_var.get()}\n")
                f.write("="*60 + "\n\n")
                
                f.write(f"{'Модель':<20} {'ТС':<10} {'Время (сек)':<15} {'Ср. уверенность':<15}\n")
                f.write("-"*60 + "\n")
                
                for result in self.results:
                    annotated_img, count, processing_time, avg_confidence, model_name, category_counts, _ = result
                    f.write(f"{model_name:<20} {count:<10} {processing_time:<15.3f} {avg_confidence:<15.3f}\n")
                
                f.write("\nИтоговая статистика по категориям (лучшая модель):\n")
                best_result = max(self.results, key=lambda x: x[1])  # Модель с наибольшим количеством обнаружений
                _, _, _, _, best_model, category_counts, _ = best_result
                
                f.write(f"Лучшая модель: {best_model}\n")
                for category in sorted(category_counts.keys()):
                    if category_counts[category] > 0:
                        f.write(f"  {category}: {category_counts[category]}\n")
            
            messagebox.showinfo("Успех", f"Все результаты сохранены в папке:\n{result_dir}")
            
            # Открываем папку с результатами
            if os.name == 'nt':
                os.startfile(result_dir)
            elif os.name == 'posix':
                os.system(f"open '{result_dir}'" if 'darwin' in os.uname().sysname.lower() else f"xdg-open '{result_dir}'")
                
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить результаты:\n{e}")

    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Настройки детекции")
        win.geometry("500x350")
        win.configure(bg="#f0f2f5")
        win.resizable(False, False)

        tk.Label(win, text="Параметры детекции", font=("Arial", 14, "bold"),
                 bg="#f0f2f5").pack(pady=10)

        # Слайдер для порога уверенности
        tk.Label(win, text="Порог уверенности (conf):", bg="#f0f2f5").pack(anchor=tk.W, padx=20)

        conf_slider = tk.Scale(
            win, from_=0.1, to=0.7, resolution=0.05,
            orient=tk.HORIZONTAL, variable=self.conf_thresh_var,
            bg="#f0f2f5", length=300
        )
        conf_slider.pack(pady=5)
        
        # Текущее значение
        value_label = tk.Label(win, text=f"Текущее значение: {self.conf_thresh_var.get():.2f}", 
                              bg="#f0f2f5")
        value_label.pack()
        
        def update_label(val):
            value_label.config(text=f"Текущее значение: {float(val):.2f}")
        
        conf_slider.config(command=update_label)

        # Информация о моделях
        info_frame = tk.Frame(win, bg="#f0f2f5")
        info_frame.pack(pady=15, padx=20, fill=tk.X)
        
        tk.Label(info_frame, text="Сравниваемые модели:", font=("Arial", 11, "bold"),
                bg="#f0f2f5").pack(anchor=tk.W)
        
        models_info = [
            "YOLOv8 Nano (n) - самая быстрая, меньше параметров",
            "YOLOv8 Small (s) - баланс скорости и точности", 
            "YOLOv8 Medium (m) - более точная, но медленнее"
        ]
        
        for info in models_info:
            tk.Label(info_frame, text=f"• {info}", bg="#f0f2f5", 
                    font=("Arial", 9), justify=tk.LEFT).pack(anchor=tk.W)

        # Информация о категориях
        tk.Label(info_frame, text="\nКатегории транспорта:", font=("Arial", 11, "bold"),
                bg="#f0f2f5").pack(anchor=tk.W, pady=(10, 0))
        
        categories_info = [
            "• Легковой: автомобили",
            "• Грузовой: грузовики",
            "• Автобус: автобусы",
            "• Мотоцикл: мотоциклы, скутеры",
            "• Велосипед: велосипеды",
            "• Другой: прочий транспорт"
        ]
        
        for info in categories_info:
            tk.Label(info_frame, text=info, bg="#f0f2f5", 
                    font=("Arial", 8), justify=tk.LEFT).pack(anchor=tk.W)

        tk.Button(win, text="Закрыть", command=win.destroy,
                  bg="#2ecc71", fg="white", padx=20, pady=5).pack(pady=10)


if __name__ == "__main__":
    root = tk.Tk()
    app = VehicleDetectorApp(root)
    root.mainloop()