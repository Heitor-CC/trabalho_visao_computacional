import sys
sys.path.insert(0, ".")  # Garante acesso à raiz do repositório (pasta src/ e models/)

from src.engine import evaluate_test_from_checkpoint
from models.custom_cnn import CustomCNN

if __name__ == "__main__":
    # Avalia a versão campeã (E3 - 4 blocos: 32 -> 64 -> 128 -> 256) no conjunto de teste isolado
    evaluate_test_from_checkpoint(
        CustomCNN(filters=(32, 64, 128, 256)),
        "results/p2_exp2_profundidade_4blocos",
        run_test=True,
    )