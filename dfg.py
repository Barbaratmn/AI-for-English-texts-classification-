import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import gradio as gr
import os
import pickle
import webbrowser
import threading
import time

# ========== ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ ==========
print("=" * 70)
print("ТЕКСТОВЫЙ КЛАССИФИКАТОР - ЗАПУСК")
print("=" * 70)

print("\n Загрузка данных...")
df = pd.read_csv('df_file.csv')

x = df['Text'].values
y = df['Label'].values

print(f" Загружено {len(df)} примеров")
print(f" Уникальные классы: {np.unique(y)}")
print(f" Распределение классов:\n{df['Label'].value_counts()}")

# Кодируем метки
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
num_classes = len(np.unique(y_encoded))

print(f"\n Кодирование классов:")
for i, name in enumerate(label_encoder.classes_):
    print(f"   {i} -> {name}")

# Разделяем данные
x_train, x_test, y_train, y_test = train_test_split(x, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# ========== TF-IDF ВЕКТОРИЗАЦИЯ ==========
print("\n Преобразование текста в числовые признаки...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english',
    min_df=2,
    max_df=0.95
)

# Преобразуем тексты в признаки
X_train = vectorizer.fit_transform(x_train).toarray()
X_test = vectorizer.transform(x_test).toarray()

print(f" Размер признакового пространства: {X_train.shape[1]} признаков")
print(f" Размер обучающей выборки: {X_train.shape}")
print(f" Размер тестовой выборки: {X_test.shape}")

# Нормализуем данные
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Преобразуем метки в one-hot
y_train = to_categorical(y_train, num_classes=num_classes)
y_test = to_categorical(y_test, num_classes=num_classes)

# ========== СОЗДАНИЕ УЛУЧШЕННОЙ МОДЕЛИ ==========
print("\n️ Создание улучшенной модели...")

model = Sequential()
model.add(Dense(1024, activation='relu', input_shape=(X_train.shape[1],)))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(512, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(256, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(num_classes, activation='softmax'))

# Используем Adam с меньшим learning rate
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

model.summary()

# ========== КОЛБЭКИ ДЛЯ УЛУЧШЕНИЯ ОБУЧЕНИЯ ==========
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=0.00001,
        verbose=1
    )
]

# ========== ОБУЧЕНИЕ МОДЕЛИ ==========
print("\n Начинаем обучение...")
print("=" * 70)

history = model.fit(
    X_train, y_train,
    epochs=200,
    batch_size=64,
    validation_split=0.15,
    callbacks=callbacks,
    verbose=1
)

print("=" * 70)

# ========== ОЦЕНКА МОДЕЛИ ==========
print("\n Оценка модели на тестовых данных...")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n Правильность распознавания на тесте: {test_accuracy * 100:.2f}%")
print(f"Потери на тесте: {test_loss:.4f}")

# Детальная статистика
from sklearn.metrics import classification_report, confusion_matrix

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

# Исправленная строка - преобразуем classes в строки
target_names = [str(name) for name in label_encoder.classes_]

print("\nДетальный отчет по каждому классу:")
print(classification_report(y_true_classes, y_pred_classes, target_names=target_names))

# Выводим матрицу ошибок
print("\nМатрица ошибок:")
print(confusion_matrix(y_true_classes, y_pred_classes))

# ========== СОХРАНЕНИЕ МОДЕЛИ И ВСПОМОГАТЕЛЬНЫХ ФАЙЛОВ ==========
print("\n Сохранение модели и компонентов...")
model.save('text_classifier_model.keras')

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Сохранено:")
print("   - text_classifier_model.keras")
print("   - tfidf_vectorizer.pkl")
print("   - label_encoder.pkl")
print("   - scaler.pkl")

CATEGORY_NAMES = {
    0: "Politics",
    1: "Sport",
    2: "Technology",
    3: "Entertainment",
    4: "Business"
}


def get_class_name(label):
    """
    Converts numeric labels into readable category names.
    """
    try:
        label_int = int(label)
        return CATEGORY_NAMES.get(label_int, str(label))
    except (ValueError, TypeError):
        return str(label)


# ========== ФУНКЦИЯ ДЛЯ ПРЕДСКАЗАНИЯ ==========

def predict_text(text, model=None, vectorizer=None, label_encoder=None, scaler=None):

    if model is None:
        if os.path.exists('text_classifier_model.keras'):

            model = load_model('text_classifier_model.keras')

            with open('tfidf_vectorizer.pkl', 'rb') as f:
                vectorizer = pickle.load(f)

            with open('label_encoder.pkl', 'rb') as f:
                label_encoder = pickle.load(f)

            with open('scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)

        else:
            return "Model not found", {}

    # Проверка пустого текста
    if text is None or str(text).strip() == "":
        return "Please enter English text", {}

    # Преобразование текста
    X = vectorizer.transform([text]).toarray()
    X = scaler.transform(X)

    # Предсказание
    probabilities = model.predict(X, verbose=0)[0]
    predicted_class = np.argmax(probabilities)

    # Получаем исходную метку
    original_label = label_encoder.inverse_transform([predicted_class])[0]

    # Красивое название класса
    class_name = get_class_name(original_label)

    # Вероятности
    probs_dict = {}

    for i, label in enumerate(label_encoder.classes_):
        readable_name = get_class_name(label)
        probs_dict[readable_name] = float(probabilities[i])

    # Сортировка
    probs_dict = dict(
        sorted(
            probs_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )
    )

    return class_name, probs_dict



# ========== ТЕСТИРОВАНИЕ НА ПРИМЕРАХ ==========
print("\n" + "=" * 70)
print("ТЕСТИРОВАНИЕ НА ПРИМЕРАХ:")
print("=" * 70)

test_examples = [
    "The government announced new tax policies to boost the economy",
    "Manchester United won the match 3-0 against Liverpool",
    "Apple released a new iPhone with advanced AI capabilities",
    "The new Marvel movie broke box office records",
    "Tesla stock price increased by 10% after strong quarterly results"
]

for i, text in enumerate(test_examples, 1):
    label, probs = predict_text(text, model, vectorizer, label_encoder, scaler)
    top_prob = max(probs.values())
    print(f"\n{i}.  {text[:60]}...")
    print(f"Предсказание: {label} (уверенность: {top_prob * 100:.1f}%)")

# ========== ЗАПУСК GRADIO ИНТЕРФЕЙСА ==========
print("\n" + "=" * 70)
print("ЗАПУСК ВЕБ-ИНТЕРФЕЙСА")
print("=" * 70)


def classify(text):
    return predict_text(text, model, vectorizer, label_encoder, scaler)


# Создаем интерфейс с улучшенным дизайном
demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(
        lines=5,
        placeholder="Enter English text for classification...\n\nExample: The government announced new tax policies to boost the economy",
        label="Input Text"
    ),
    outputs=[
        gr.Textbox(label="Predicted Class", lines=1),
        gr.Label(label=" Class Probabilities", num_top_classes=5)
    ],
    title="Advanced Text Classifier - Varvara Voronina",
    description="""
    ###  Нейросеть для классификации английских текстов по темам

    **Доступные темы:** Politics, Sport, Technology, Entertainment, Business

    **Как работает:** Анализирует содержание текста с помощью TF-IDF и глубокой нейронной сети
    """,
    examples=[
        ["The president signed a new law to improve healthcare"],
        ["The basketball player scored 40 points last night"],
        ["New AI model can generate realistic images from text"],
        ["The concert was amazing, best live performance ever"],
        ["Stock markets rallied after positive economic data"],
        ["Parliament voted on the new budget proposal"],
        ["The tennis champion won Wimbledon for the third time"],
        ["New smartphone has a revolutionary camera system"]
    ],
    theme="soft"
)


# Функция для открытия браузера
def open_browser():
    time.sleep(2)
    webbrowser.open('http://127.0.0.1:7860')


# Запускаем с автоматическим открытием браузера
threading.Thread(target=open_browser, daemon=True).start()

# Запускаем Gradio с публичной ссылкой
print("\n ЗАПУСК:")
print("Локальная ссылка: http://127.0.0.1:7860")
print("Публичная ссылка: Создается...")
print("Поделиться: нажмите Ctrl+Click на публичную ссылку")
print("\n" + "=" * 70)
print("ИНТЕРФЕЙС ЗАПУЩЕН! БРАУЗЕР ОТКРОЕТСЯ АВТОМАТИЧЕСКИ")
print("=" * 70)

demo.launch(
    share=True,
    inbrowser=False,
    server_name="127.0.0.1",
    server_port=7860
)