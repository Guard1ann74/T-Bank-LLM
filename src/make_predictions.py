import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os
from peft import PeftModel
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Автоматически определяем путь к корневой папке проекта
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
data_path = os.path.join(project_root, 'data')
model_path = os.path.join(project_root, 'fine_tuned_model')
submission_path = os.path.join(project_root, 'submission')

# Создаем папку submission, если она не существует
os.makedirs(submission_path, exist_ok=True)

# Проверка доступности GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Используется устройство: {device}")

# Определяем отображение меток
labels = [
    "бытовая техника",
    "нет товара",
    "обувь",
    "одежда",
    "посуда",
    "текстиль",
    "товары для детей",
    "украшения и аксессуары",
    "электроника"
]
label_map = {i: label for i, label in enumerate(labels)}

print("Загрузка модели и токенизатора...")
try:
    # Загружаем базовую модель
    base_model = AutoModelForSequenceClassification.from_pretrained("cointegrated/rubert-tiny2", num_labels=len(labels))

    # Загружаем дообученную модель с LoRA
    model = PeftModel.from_pretrained(base_model, model_path)
    model.eval()

    # Загружаем токенизатор
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Модель и токенизатор успешно загружены.")
except Exception as e:
    print(f"Ошибка при загрузке модели: {e}")
    exit()

print("Загрузка тестовых данных...")
try:
    df_test = pd.read_csv(os.path.join(data_path, 'test.csv'))
    df_test.dropna(subset=['text'], inplace=True)
    test_texts = df_test['text'].tolist()
    print("Тестовый датасет успешно загружен.")
except FileNotFoundError:
    print("Ошибка: Файл 'test.csv' не найден. Убедитесь, что он находится в папке data.")
    exit()


# Токенизация тестовых данных
def tokenize_function(texts):
    return tokenizer(texts, padding="max_length", truncation=True, max_length=128, return_tensors='pt')


# Используем DataLoader для обработки данных по батчам, чтобы избежать нехватки памяти
tokenized_inputs = tokenize_function(test_texts)
test_dataset = TensorDataset(tokenized_inputs['input_ids'], tokenized_inputs['attention_mask'])
test_dataloader = DataLoader(test_dataset, batch_size=32)

all_predictions = []

print("Получение предсказаний...")
with torch.no_grad():
    for batch in test_dataloader:
        input_ids = batch[0].to(device)
        attention_mask = batch[1].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
        all_predictions.extend(predictions.cpu().numpy())

# Преобразование предсказаний в категории
predicted_categories = [label_map[p] for p in all_predictions]

print("Создание submission файла...")
submission_df = pd.DataFrame({'category': predicted_categories})
submission_df.to_csv(os.path.join(submission_path, 'submission.csv'), index=False)

print("Готово! Файл 'submission.csv' сохранен в папке submission.")