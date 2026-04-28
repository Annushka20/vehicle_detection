import sys
import os

# Добавляем возможные пути к Python
possible_paths = [
    r"C:\Users\Аннушка\AppData\Local\Programs\Python\Python313",
    r"C:\Users\Аннушка\AppData\Local\Programs\Python\Python312",
    r"C:\Users\Аннушка\AppData\Local\Programs\Python\Python311",
]

for path in possible_paths:
    python_exe = os.path.join(path, "python.exe")
    if os.path.exists(python_exe):
        print(f"Найден Python: {python_exe}")
        
        # Запускаем нашу программу
        script_path = os.path.join(os.getcwd(), "vehicle_detection.py")
        os.system(f'"{python_exe}" "{script_path}"')
        break
else:
    print("Python не найден. Установите Python с python.org")
    input("Нажмите Enter для выхода...")