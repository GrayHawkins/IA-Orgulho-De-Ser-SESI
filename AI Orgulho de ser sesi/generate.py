import torch
import torch.nn as nn
from ia_generativa_basica import CharLSTM

# Detectar GPU/CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Carregar modelo salvo ===
checkpoint = torch.load("modelo_treinado.pth", map_location=device)

# Reconstruir modelo
model = CharLSTM(vocab_size=len(checkpoint["itos"])).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

stoi = checkpoint["stoi"]
itos = checkpoint["itos"]
seq_len = checkpoint["seq_len"]

# === Função para gerar texto ===
def generate_text(start_text="O", length=200, temperature=1.0):
    model.eval()
    input_seq = torch.tensor([stoi[ch] for ch in start_text], dtype=torch.long).unsqueeze(0).to(device)

    hidden = None
    generated = start_text

    for _ in range(length):
        out, hidden = model(input_seq, hidden)
        out = out[:, -1, :]  # pegar último passo

        # aplicar temperatura (controle de criatividade)
        probs = torch.softmax(out / temperature, dim=-1).squeeze()

        # amostrar próximo char
        next_idx = torch.multinomial(probs, num_samples=1).item()
        next_char = itos[next_idx]

        generated += next_char

        # preparar próximo input
        input_seq = torch.tensor([[next_idx]], dtype=torch.long).to(device)

    return generated


# === Testar geração ===
print("=== Texto Gerado ===")
print(generate_text(start_text="O", length=300, temperature=0.8))
