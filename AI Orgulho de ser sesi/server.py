from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from ia_generativa_basica import CharLSTM

# Detecta GPU automaticamente
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🔧 Usando dispositivo:", device)

# --- carregar modelo salvo ---
checkpoint = torch.load("modelo_treinado.pth", map_location=device)

class DummyDS:
    def __init__(self, stoi, itos, seq_len):
        self.stoi = stoi
        self.itos = itos
        self.seq_len = seq_len
        self.vocab_size = len(stoi)

ds = DummyDS(checkpoint["stoi"], checkpoint["itos"], checkpoint["seq_len"])
model = CharLSTM(vocab_size=ds.vocab_size).to(device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# Função de geração
def generate_text(model, start_text, ds, length=100):
    model.eval()
    input_seq = torch.tensor([ds.stoi.get(c, 0) for c in start_text[-ds.seq_len:]], dtype=torch.long).unsqueeze(0).to(device)
    hidden = None
    generated = start_text
    with torch.no_grad():
        for _ in range(length):
            output, hidden = model(input_seq, hidden)
            probs = torch.softmax(output[0, -1], dim=0)
            idx = torch.multinomial(probs, 1).item()
            char = ds.itos[idx]
            generated += char
            input_seq = torch.cat([input_seq[:, 1:], torch.tensor([[idx]], device=device)], dim=1)
    return generated

# Flask API
app = Flask(__name__)
CORS(app)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_msg = data.get("message", "")
    response = generate_text(model, user_msg, ds, length=80)
    return jsonify({"reply": response})

if __name__ == "__main__":
    app.run(port=5000)
