import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from ia_generativa_basica import CharDataset, CharLSTM

# Detectar GPU ou CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🔧 Usando dispositivo:", device)

# === Carregar dataset ===
with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Usar mais dados agora (não cortar tanto)
text = text[:5000]  # ajuste conforme o tamanho do seu dataset

# Criar dataset
seq_len = 30
dataset = CharDataset(text, seq_len=seq_len)

if len(dataset) == 0:
    raise ValueError("❌ Dataset vazio! Aumente o texto ou reduza seq_len.")

# Criar DataLoader
loader = DataLoader(dataset, batch_size=64, shuffle=True)  # batch maior acelera treino

print("📊 Tamanho do dataset:", len(dataset))
print("📦 Batches por época:", len(loader))

# Criar modelo
model = CharLSTM(vocab_size=dataset.vocab_size).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.003)
criterion = nn.CrossEntropyLoss()

# Função de geração simples para acompanhar o treino
def quick_generate(start_text="O", length=100, temperature=0.8):
    model.eval()
    input_seq = torch.tensor([dataset.stoi[ch] for ch in start_text], dtype=torch.long).unsqueeze(0).to(device)
    hidden = None
    generated = start_text
    for _ in range(length):
        out, hidden = model(input_seq, hidden)
        out = out[:, -1, :]
        probs = torch.softmax(out / temperature, dim=-1).squeeze()
        next_idx = torch.multinomial(probs, num_samples=1).item()
        next_char = dataset.itos[next_idx]
        generated += next_char
        input_seq = torch.tensor([[next_idx]], dtype=torch.long).to(device)
    return generated

# === Treino ===
epochs = 200   # <<<<<<<< ALTERADO PARA 200
print("🚀 Iniciando treino...")
for epoch in range(epochs):
    total_loss = 0
    model.train()

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out, _ = model(x)  # (B, seq_len, vocab_size)

        out = out[:, :-1, :]
        y = y[:, 1:]

        loss = criterion(out.reshape(-1, dataset.vocab_size), y.reshape(-1))
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"✅ Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

    # A cada 10 épocas, mostrar exemplo de texto
    if (epoch + 1) % 10 == 0:
        print("📝 Exemplo de texto gerado:")
        print(quick_generate(start_text="O", length=200, temperature=0.8))
        print("-" * 50)

# === Salvar modelo ===
torch.save({
    "model_state": model.state_dict(),
    "stoi": dataset.stoi,
    "itos": dataset.itos,
    "seq_len": dataset.seq_len,
}, "modelo_treinado.pth")

print("💾 Modelo salvo em modelo_treinado.pth")
print("🎉 Treino concluído!")
