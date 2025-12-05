"""Data preprocessing and synthetic data generation for text-to-SQL."""

import json
import random
from pathlib import Path


SCHEMA_CONTEXT = """
Tables:
- customers (customer_id, name, email, city, country, created_at)
- products (product_id, name, category, price, stock_quantity)
- orders (order_id, customer_id, order_date, total_amount, status)
- order_items (item_id, order_id, product_id, quantity, unit_price)
"""

# Templates for synthetic data generation
TEMPLATES = [
    ("Show all {table}", "SELECT * FROM {table}"),
    ("List all {table}", "SELECT * FROM {table}"),
    ("Get all {column} from {table}", "SELECT {column} FROM {table}"),
    ("Find {table} where {column} = '{value}'", "SELECT * FROM {table} WHERE {column} = '{value}'"),
    ("Count all {table}", "SELECT COUNT(*) FROM {table}"),
    ("Show {table} ordered by {column}", "SELECT * FROM {table} ORDER BY {column}"),
    ("Get top {n} {table} by {column}", "SELECT * FROM {table} ORDER BY {column} DESC LIMIT {n}"),
    ("Find {table} with {column} greater than {num}", "SELECT * FROM {table} WHERE {column} > {num}"),
    ("Show average {column} from {table}", "SELECT AVG({column}) FROM {table}"),
    ("Get total {column} from {table}", "SELECT SUM({column}) FROM {table}"),
]

TABLE_COLUMNS = {
    "customers": ["customer_id", "name", "email", "city", "country", "created_at"],
    "products": ["product_id", "name", "category", "price", "stock_quantity"],
    "orders": ["order_id", "customer_id", "order_date", "total_amount", "status"],
    "order_items": ["item_id", "order_id", "product_id", "quantity", "unit_price"],
}

SAMPLE_VALUES = {
    "city": ["New York", "London", "Tokyo", "Paris", "Berlin"],
    "country": ["USA", "UK", "Japan", "France", "Germany"],
    "category": ["Electronics", "Clothing", "Books", "Food", "Sports"],
    "status": ["pending", "shipped", "delivered", "cancelled"],
}


def generate_synthetic_data(num_samples: int = 500) -> list[dict]:
    """Generate synthetic question-SQL pairs."""
    data = []
    
    for _ in range(num_samples):
        template_nl, template_sql = random.choice(TEMPLATES)
        table = random.choice(list(TABLE_COLUMNS.keys()))
        column = random.choice(TABLE_COLUMNS[table])
        
        replacements = {
            "table": table,
            "column": column,
            "value": random.choice(SAMPLE_VALUES.get(column, ["example"])),
            "n": str(random.randint(5, 20)),
            "num": str(random.randint(10, 1000)),
        }
        
        try:
            question = template_nl.format(**replacements)
            sql = template_sql.format(**replacements)
            data.append({"question": question, "sql": sql})
        except KeyError:
            continue
    
    return data


def format_input(question: str, schema: str = SCHEMA_CONTEXT) -> str:
    """Format input for the model."""
    return f"Convert to SQL:\nSchema: {schema.strip()}\nQuestion: {question}\nSQL:"


def create_dataset(output_dir: str = "./data", train_size: int = 400, val_size: int = 100):
    """Create train and validation datasets."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_data = generate_synthetic_data(train_size + val_size)
    random.shuffle(all_data)
    
    train_data = all_data[:train_size]
    val_data = all_data[train_size:]
    
    with open(output_path / "train.json", "w") as f:
        json.dump(train_data, f, indent=2)
    
    with open(output_path / "val.json", "w") as f:
        json.dump(val_data, f, indent=2)
    
    print(f"Created {len(train_data)} training samples and {len(val_data)} validation samples")


if __name__ == "__main__":
    create_dataset()
