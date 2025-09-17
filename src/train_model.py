import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from datasets import Dataset
import os

# Автоматически определяем путь к корневой папке проекта
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
data_path = os.path.join(project_root, 'data')

# Проверка доступности GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Используется устройство: {device}")

# Загружаем размеченный датасет
try:
    df_train = pd.read_csv(os.path.join(data_path, 'train_labeled.csv'))
    print("Размеченный датасет успешно загружен.")
except FileNotFoundError:
    print("Ошибка: Файл data/train_labeled.csv не найден. Сначала запустите data_preprocessing.py.")
    exit()

# Определяем метки
labels = sorted(df_train['category'].unique().tolist())
label_map = {label: i for i, label in enumerate(labels)}
df_train['labels'] = df_train['category'].map(label_map)

# Разбиваем данные на train и validation
# Убрали stratify=y, чтобы избежать ошибки с категориями, где 1 элемент
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df_train['text'].tolist(), df_train['labels'].tolist(), test_size=0.1, random_state=42
)

# Загружаем токенизатор и базовую модель
model_name = "cointegrated/rubert-tiny2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(labels))

# Настраиваем токенизатор для правильной обработки текстов
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Токенизация данных
def tokenize_function(examples):
    return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=128)

train_dataset = Dataset.from_dict({'text': train_texts, 'labels': train_labels})
val_dataset = Dataset.from_dict({'text': val_texts, 'labels': val_labels})

tokenized_train_dataset = train_dataset.map(tokenize_function, batched=True)
tokenized_val_dataset = val_dataset.map(tokenize_function, batched=True)

# Применяем LoRA
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=['query', 'key', 'value'],
    lora_dropout=0.05,
    bias="none"
)

model = get_peft_model(model, config)
model.print_trainable_parameters()

# Настройки для обучения
training_args = TrainingArguments(
    output_dir="./fine_tuned_model",
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    report_to="none",
)

# Метрика F1
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    f1_weighted = f1_score(labels, predictions, average='weighted')
    return {'f1_weighted': f1_weighted}

# Создание и запуск тренера
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train_dataset,
    eval_dataset=tokenized_val_dataset,
    compute_metrics=compute_metrics,
)

print("Начало дообучения модели...")
trainer.train()

model.save_pretrained(os.path.join(project_root, "fine_tuned_model"))
tokenizer.save_pretrained(os.path.join(project_root, "fine_tuned_model"))
print("Дообучение завершено. Модель сохранена в папке 'fine_tuned_model'.")