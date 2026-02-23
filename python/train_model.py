from dota_ai.dataset import load_jsonl_dataset
from dota_ai.train import save_model, train_logistic_model


def main() -> None:
    x, y = load_jsonl_dataset("data/sample_matches.jsonl")
    model = train_logistic_model(x, y, epochs=1200, learning_rate=0.0000008)
    save_model(model, "data/trained_model.json")
    print("Model saved to data/trained_model.json")


if __name__ == "__main__":
    main()
