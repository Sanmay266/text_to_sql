"""Model loading and inference for text-to-SQL."""

import yaml
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from preprocess import format_input, SCHEMA_CONTEXT

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.resolve()


class TextToSQL:
    """Text-to-SQL model wrapper."""
    
    def __init__(self, config_path: str = None, checkpoint: str = None):
        config_path = config_path or SCRIPT_DIR.parent / "config.yaml"
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        model_name = checkpoint or self.config["model"]["name"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()
    
    def predict(self, question: str, schema: str = None) -> str:
        """Convert natural language question to SQL."""
        schema = schema or SCHEMA_CONTEXT
        input_text = format_input(question, schema)
        
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=self.config["model"]["max_input_length"],
            truncation=True
        )
        
        outputs = self.model.generate(
            **inputs,
            max_length=self.config["model"]["max_output_length"],
            num_beams=self.config["inference"]["num_beams"],
            early_stopping=True
        )
        
        sql = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return sql.strip()
    
    def predict_batch(self, questions: list[str]) -> list[str]:
        """Batch prediction."""
        return [self.predict(q) for q in questions]


def main():
    """Demo inference."""
    model = TextToSQL()
    
    test_questions = [
        "Show all customers",
        "Find products with price greater than 100",
        "Count all orders",
        "Get customers from New York",
    ]
    
    print("Text-to-SQL Demo\n" + "=" * 40)
    for q in test_questions:
        sql = model.predict(q)
        print(f"Q: {q}")
        print(f"SQL: {sql}\n")


if __name__ == "__main__":
    main()
