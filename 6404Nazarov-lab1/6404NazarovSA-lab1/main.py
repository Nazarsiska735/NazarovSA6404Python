"""
main.py

Пример лабораторной работы по курсу "Технологии программирования на Python".

Модуль предназначен для демонстрации работы с обработкой изображений.
Реализован консольный интерфейс для применения различных методов обработки к изображению:
- обнаружение границ (edges)
- обнаружение углов (corners)
- обнаружение окружностей (circles)
- свёртка (convolution)
- преобразование в полутоновое (grayscale)
- гамма-коррекция (gamma)

Запуск:
    python main.py <метод> <путь_к_изображению> [-o путь_для_сохранения] [--impl implementation_type] [--gamma значение]

Аргументы:
    метод: edges | corners | circles | convolution | grayscale | gamma
    путь_к_изображению: путь к входному изображению
    -o, --output: путь для сохранения результата (по умолчанию: <имя_входного_файла>_result.png)
    --impl: выбор реализации (opencv или numpy, по умолчанию: opencv)
    --gamma: значение гамма-коррекции (только для метода gamma, по умолчанию: 2.2)

Пример:
    python main.py edges input.jpg
    python main.py corners input.jpg -o corners_result.png --impl numpy
    python main.py convolution input.jpg --impl opencv
    python main.py grayscale input.jpg
    python main.py gamma input.jpg --gamma 1.5

Автор: [Ваше имя]
"""

import argparse
import os
import sys

import cv2
import numpy as np

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Обработка изображения с помощью методов ImageProcessing.",
    )
    parser.add_argument(
        "method",
        choices=["edges", "corners", "circles", "convolution", "grayscale", "gamma"],
        help="Метод обработки: edges, corners, circles, convolution, grayscale, gamma",
    )
    parser.add_argument(
        "input",
        help="Путь к входному изображению",
    )
    parser.add_argument(
        "-o", "--output",
        help="Путь для сохранения результата (по умолчанию: <input>_result.png)",
    )
    parser.add_argument(
        "--impl",
        choices=["opencv", "numpy"],
        default="opencv",
        help="Выбор реализации: opencv (с библиотекой OpenCV) или numpy (чистый NumPy)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=2.2,
        help="Значение гамма-коррекции (только для метода gamma, по умолчанию: 2.2)",
    )

    args = parser.parse_args()

    # Загрузка изображения
    image = cv2.imread(args.input)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {args.input}")
        return

    # Выбор реализации
    try:
        if args.impl == "opencv":
            # Пытаемся импортировать OpenCV реализацию
            try:
                from implementation.image_processing import ImageProcessing as OpenCVImageProcessing
                processor = OpenCVImageProcessing()
                print("Используется реализация с OpenCV")
                # OpenCV работает с BGR, конвертируем в RGB для обработки
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            except ImportError:
                print("Ошибка: реализация с OpenCV не найдена. Убедитесь, что директория 'implementation' существует.")
                return
        else:
            # Используем NumPy реализацию
            from my_implementation import ImageProcessing as NumPyImageProcessing
            processor = NumPyImageProcessing()
            print("Используется реализация с NumPy")
            # NumPy реализация ожидает RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    except ImportError as e:
        print(f"Ошибка импорта: {e}")
        print("Убедитесь, что все необходимые пакеты установлены и структура директорий правильная.")
        return

    # Выбор метода
    try:
        if args.method == "edges":
            result = processor.edge_detection(image_rgb)
        elif args.method == "corners":
            result = processor.corner_detection(image_rgb)
        elif args.method == "circles":
            result = processor.circle_detection(image_rgb)
        elif args.method == "convolution":
            # Пример ядра для свёртки (размытие)
            kernel = np.ones((3, 3)) / 9.0
            result = processor._convolution(image_rgb, kernel)
        elif args.method == "grayscale":
            result = processor._rgb_to_grayscale(image_rgb)
        elif args.method == "gamma":
            result = processor._gamma_correction(image_rgb, args.gamma)
        else:
            print("Ошибка: неизвестный метод")
            return
    except Exception as e:
        print(f"Ошибка при обработке изображения: {e}")
        return

    # Обработка результата для сохранения
    # Для методов, возвращающих одноканальное изображение
    if len(result.shape) == 2:
        # ФИКС: Проверяем тип данных и конвертируем в uint8 если нужно
        if result.dtype != np.uint8:
            # Нормализуем значения к диапазону 0-255
            if np.max(result) > 0:  # Избегаем деления на ноль
                result = (result * 255.0 / np.max(result)).astype(np.uint8)
            else:
                result = result.astype(np.uint8)
        # Для grayscale сохраняем как одноканальное, для остальных методов конвертируем в BGR
        if args.method != "grayscale":
            result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    else:
        # Для многоканальных изображений
        # Проверяем тип данных
        if result.dtype != np.uint8:
            if np.max(result) > 0:
                result = (result * 255.0 / np.max(result)).astype(np.uint8)
            else:
                result = result.astype(np.uint8)
        # Конвертируем из RGB в BGR для OpenCV
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    # Определение пути для сохранения
    if args.output:
        output_path = args.output
    else:
        base, ext = os.path.splitext(args.input)
        impl_suffix = "_numpy" if args.impl == "numpy" else "_opencv"
        method_suffix = f"_{args.method}"
        # Добавляем значение гамма для метода gamma
        if args.method == "gamma":
            method_suffix += f"_{args.gamma}"
        output_path = f"{base}{method_suffix}{impl_suffix}.png"

    # Сохранение результата
    try:
        cv2.imwrite(output_path, result)
        print(f"Результат сохранён в {output_path}")
    except Exception as e:
        print(f"Ошибка при сохранении результата: {e}")

if __name__ == "__main__":
    main()