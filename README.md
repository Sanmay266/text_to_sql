# Text-to-SQL Lightweight Model

Fine-tuned small model that converts natural language queries to SQL for a specific schema.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Training Data

```bash
cd src
python preprocess.py
```

### 2. Fine-tune Model

```bash
python train.py
```

### 3. Run Inference

```bash
python model.py
```

### 4. Evaluate

```bash
python evaluate.py
```

## Configuration

Edit `config.yaml` to customize:
- Model selection
- Training hyperparameters
- Input/output lengths

## Schema

Default schema is an e-commerce database with:
- `customers` - Customer information
- `products` - Product catalog
- `orders` - Order records
- `order_items` - Order line items

## Example

```python
from src.model import TextToSQL

model = TextToSQL()
sql = model.predict("Show all customers from New York")
# Output: SELECT * FROM customers WHERE city = 'New York'
```
