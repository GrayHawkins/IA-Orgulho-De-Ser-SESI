"""
IA generativa básica: modelo de linguagem caractere-a-caractere com PyTorch (LSTM)

O que faz:
- Lê um texto de treino (ex: um .txt com poemas, letras, artigos, etc).
- Treina um pequeno modelo LSTM para prever o próximo caractere.
- Gera texto novo a partir de um prompt (semente), usando temperatura.

Como usar:
1) Instale dependências:  pip install torch tqdm
2) Coloque um arquivo de treino (por exemplo, "treino.txt") na mesma pasta.
3) Rode:  python ia_generativa_basica.py --data treino.txt --epochs 10 --seq-len 120 --hidden 256
4) Gere texto:  python ia_generativa_basica.py --data treino.txt --generate --prompt "Era uma vez" --length 500 --temperature 0.9

Dicas:
- Quanto mais texto, melhor o resultado.
- Aumente epochs, hidden e seq-len para mais qualidade (custa mais tempo).
- Brinque com a temperatura (0.71.2): baixa = mais conservador, alta = mais criativo.
"""

import argparse
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ----------------------------
# Dataset caractere-a-caractere
# ----------------------------
class CharDataset(Dataset):
    def __init__(self, text, seq_len):
        self.text = text
        self.seq_len = seq_len
        self.chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(self.chars)
        # Converte o texto inteiro para índices
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
 
    def __len__(self):
        return max(0, len(self.data) - self.seq_len)


    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1]
        return x, y

# ----------------------------
# Modelo LSTM simples
# ----------------------------
class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_size=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embed(x)  # (B, T, E)
        out, hidden = self.lstm(x, hidden)  # (B, T, H)
        logits = self.fc(out)  # (B, T, V)
        return logits, hidden

# ----------------------------
# Utilitários de geração
# ----------------------------
@torch.no_grad()
def generate(model, ds: CharDataset, prompt: str, length: int = 500, temperature: float = 1.0, device="cpu"):
    model.eval()
    if not prompt:
        # começa com um caractere aleatório
        prompt = random.choice(ds.chars)

    # Converte prompt para índices
    input_idxs = torch.tensor([[ds.stoi.get(ch, 0) for ch in prompt]], dtype=torch.long, device=device)
    hidden = None
    generated = list(prompt)

    for _ in range(length):
        logits, hidden = model(input_idxs[:, -1:].to(device), hidden)
        # Pegamos o último passo de tempo
        last_logits = logits[:, -1, :] / max(temperature, 1e-6)
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        next_char = ds.itos[next_id.item()]
        generated.append(next_char)
        input_idxs = torch.cat([input_idxs, next_id], dim=1)
    return "".join(generated)

# ----------------------------
# Loop de treino
# ----------------------------

def train(model, dataloader, epochs, lr, device="cpu"):
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for x, y in tqdm(dataloader, desc=f"Época {epoch}/{epochs}"):
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            # reshape para CrossEntropy: (B*T, V) vs (B*T)
            loss = criterion(logits.view(-1, logits.size(-1)), y.reshape(-1))

            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            total_loss += loss.item()
        avg = total_loss / max(1, len(dataloader))
        print(f"loss_médio={avg:.4f}")

# ----------------------------
# Main (CLI)
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="IA generativa básica (LSTM char-level)")
    parser.add_argument("--data", type=str, default=None, help="Caminho do arquivo de texto para treino (ex: treino.txt)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=120)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--embed", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--generate", action="store_true", help="Em vez de treinar, apenas gerar texto")
    parser.add_argument("--prompt", type=str, default="", help="Texto inicial para geração")
    parser.add_argument("--length", type=int, default=500, help="Comprimento do texto gerado")
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    # Carrega dados
    if args.data is None or not Path(args.data).exists():
        exemplo = (
            "Era uma vez, em um reino distante, um programador curioso que decidiu treinar uma IA. "
            "Ele alimentou a máquina com histórias, poemas e canções, e esperou para ver o que ela criaria. "
            "Com o tempo, a IA começou a escrever por conta própria, tecendo palavras como quem borda sonhos.\n"
        )
        print("[Aviso] Arquivo de dados não encontrado. Usando texto de exemplo reduzido (resultados limitados).\n")
        text = exemplo
    else:
        text = Path(args.data).read_text(encoding="utf-8")

    # Constrói dataset e dataloader
    ds = CharDataset(text, seq_len=args.seq_len)

    model = CharLSTM(
        vocab_size=ds.vocab_size,
        embed_dim=args.embed,
        hidden_size=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
    ).to(args.device)

    if args.generate:
        # Geração com pesos aleatórios não dá bom; tente treinar antes! Ainda assim, deixamos a opção.
        out = generate(model, ds, prompt=args.prompt, length=args.length, temperature=args.temperature, device=args.device)
        print("\n===== TEXTO GERADO =====\n")
        print(out)
        return

    # Treino
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)
    print(f"Vocab: {ds.vocab_size} caracteres | Amostras: {len(ds)} | Dispositivo: {args.device}")
    train(model, loader, epochs=args.epochs, lr=args.lr, device=args.device)

    # Geração pós-treino
    print("\nGerando amostra...\n")
    sample = generate(model, ds, prompt="Era uma vez", length=400, temperature=0.9, device=args.device)
    print(sample)

if __name__ == "__main__":
    main()
