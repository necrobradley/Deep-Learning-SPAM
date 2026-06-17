

# Import grader package
!pip install rggrader
from rggrader import submit, submit_image
```

```python
# Write any package/module installation that you need
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, SpatialDropout1D

# pip install goes here, this helps declutter your output below

!pip install fastbook
!pip install tensorflow numpy
!pip install rggrader
!pip install openpyxl
```

```python
# Load your data
data = pd.read_csv('spam.csv', encoding='latin-1')
data = data[['v1', 'v2']]  # Select relevant columns
data.columns = ['label', 'text']  # Rename columns for clarity

# Encode labels
label_encoder = LabelEncoder()
data['label'] = label_encoder.fit_transform(data['label'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(data['text'], data['label'], test_size=0.2, random_state=42)

# Tokenize and pad sequences
tokenizer = Tokenizer(num_words=5000, oov_token='<OOV>')
tokenizer.fit_on_texts(X_train)
word_index = tokenizer.word_index

train_sequences = tokenizer.texts_to_sequences(X_train)
train_padded = pad_sequences(train_sequences, maxlen=100, padding='post', truncating='post')

test_sequences = tokenizer.texts_to_sequences(X_test)
test_padded = pad_sequences(test_sequences, maxlen=100, padding='post', truncating='post')
```

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional

# Define your Deep Learning Model
model = Sequential([
    Embedding(input_dim=5000, output_dim=64, input_length=100),
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.5),
    Bidirectional(LSTM(64)),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()
```

```python
# Define the number of epochs
epochs = 10

# Train the model
history = model.fit(train_padded, y_train, epochs=epochs, validation_data=(test_padded, y_test))
```

```python
# Evaluate the model
loss, accuracy = model.evaluate(test_padded, y_test)
print(f'Test Accuracy: {accuracy * 100:.2f}%')

# Additional metrics and evaluation (optional)
from sklearn.metrics import classification_report, confusion_matrix

# Predicting the Test set results
y_pred = (model.predict(test_padded) > 0.5).astype("int32")

# Classification Report
print(classification_report(y_test, y_pred))

# Confusion Matrix
print(confusion_matrix(y_test, y_pred))

dl_loss_value = loss
dl_accuracy = accuracy
```

```python
# Submit Method
print(f"Deep Learning Model Loss: {dl_loss_value}")
print(f"Deep Learning Model Accuracy: {dl_accuracy}")

```
