# ============================================================
#  API TEE MEDICALE — ResNet-18 sécurisé
#  Login : admin / tee2024
#  POST /diagnostiquer  → envoyer une image rx
# ============================================================

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import torch, torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image
import io, os, hashlib, json, secrets, time
import numpy as np

print("=" * 60)
print("   DEMARRAGE API TEE MEDICALE")
print("=" * 60)

# --- Chargement sécurisé ---
with open("cle_medicale.key", "rb") as f:
    cle = f.read()
with open("meta_medical.json") as f:
    meta = json.load(f)

aesgcm = AESGCM(cle)
with open("modele_medical.bin", "rb") as f:
    data = f.read()

bytes_modele = aesgcm.decrypt(data[:12], data[12:], None)

hash_verifie = hashlib.sha256(bytes_modele).hexdigest()
assert hash_verifie == meta["hash_modele"], "ALERTE : modele corrompu !"
print(f"[OK] Integrite verifiee : {hash_verifie[:32]}...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[OK] Dispositif : {device}")

modele = models.resnet18(weights=None)
modele.fc = nn.Linear(modele.fc.in_features, 2)
modele.load_state_dict(torch.load(io.BytesIO(bytes_modele), map_location=device))
modele = modele.to(device)
modele.eval()
print(f"[OK] Modele charge — precision connue : {meta['precision']}%")
print(f"[OK] Overhead TEE mesure : {meta.get('overhead_inference_pct', 'N/A')}%")
print("[OK] API prete !\n")

# --- Preprocessing ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- API ---
app      = FastAPI(title="TEE Medical — Diagnostic Pneumonie Sécurisé")
security = HTTPBasic()
CLASSES  = meta["classes"]  # ['NORMAL', 'PNEUMONIA']

def verifier_mdp(credentials: HTTPBasicCredentials = Depends(security)):
    ok_u = secrets.compare_digest(credentials.username, "admin")
    ok_p = secrets.compare_digest(credentials.password, "tee2024")
    if not (ok_u and ok_p):
        raise HTTPException(status_code=401, detail="Acces refuse")
    return credentials.username

@app.get("/")
def accueil():
    return {
        "service"  : "TEE Medical — Diagnostic Pneumonie",
        "modele"   : "ResNet-18",
        "precision": f"{meta['precision']}%",
        "overhead" : f"{meta.get('overhead_inference_pct', 'N/A')}%",
        "auth"     : "HTTP Basic — admin/tee2024"
    }

@app.get("/stats")
def stats(utilisateur: str = Depends(verifier_mdp)):
    return {
        "modele"                    : "ResNet-18",
        "precision_test"            : f"{meta['precision']}%",
        "classes"                   : CLASSES,
        "overhead_inference_tee"    : f"{meta.get('overhead_inference_pct')}%",
        "temps_sans_chiffrement_ms" : meta.get('temps_inference_sans_ms'),
        "temps_avec_chiffrement_ms" : meta.get('temps_inference_avec_ms'),
        "vram_utilisee_mo"          : meta.get('vram_utilisee_mo'),
        "chiffrement"               : "AES-256-GCM",
        "integrite"                 : "SHA-256"
    }

@app.post("/diagnostiquer")
async def diagnostiquer(
    fichier: UploadFile = File(...),
    utilisateur: str = Depends(verifier_mdp)
):
    # Lire l'image
    contenu = await fichier.read()
    image = Image.open(io.BytesIO(contenu)).convert("RGB")
    tensor = transform(image).unsqueeze(0)

    # Simulation TEE : chiffrer le tenseur avant GPU
    img_bytes  = tensor.numpy().tobytes()
    nonce      = os.urandom(12)
    chiffre    = aesgcm.encrypt(nonce, img_bytes, None)
    dechiffre  = aesgcm.decrypt(nonce, chiffre, None)

    arr    = np.frombuffer(dechiffre, dtype=np.float32).reshape(1, 3, 224, 224).copy()
    x      = torch.from_numpy(arr).to(device)

    debut  = time.perf_counter()
    with torch.no_grad():
        sortie = modele(x)
    fin    = time.perf_counter()

    probs    = torch.softmax(sortie, dim=1)[0]
    classe   = sortie.argmax(dim=1).item()
    confiance = probs[classe].item()

    diagnostic = "PNEUMONIE DETECTEE 🔴" if CLASSES[classe] == "PNEUMONIA" else "NORMAL ✅"

    print(f"[LOG] {utilisateur} | {fichier.filename} | "
          f"{diagnostic} ({confiance*100:.1f}%) | "
          f"{(fin-debut)*1000:.1f}ms")

    return {
        "fichier"      : fichier.filename,
        "diagnostic"   : diagnostic,
        "confiance"    : f"{confiance*100:.1f}%",
        "scores"       : {
            "NORMAL"    : f"{probs[0].item()*100:.1f}%",
            "PNEUMONIE" : f"{probs[1].item()*100:.1f}%"
        },
        "temps_inference_ms" : round((fin-debut)*1000, 2),
        "protection"   : "AES-256-GCM + SHA-256"
    }

if __name__ == "__main__":
    import uvicorn
    print("API disponible sur  : http://127.0.0.1:8000")
    print("Documentation sur   : http://127.0.0.1:8000/docs")
    print("Stats overhead sur  : http://127.0.0.1:8000/stats")
    print("Login              : admin / tee2024\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)