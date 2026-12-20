"""Create a local .env with fresh secrets and print the plain API keys ONCE.
The service only ever stores SHA-256 hashes of the keys."""
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraudmlops.security import new_key  # noqa: E402

env = Path(__file__).resolve().parents[1] / ".env"
if env.exists():
    sys.exit(".env already exists - delete it to rotate all secrets")
pairs, plain = [], {}
for role in ("caseworker", "auditor", "admin"):
    k, h = new_key()
    pairs.append(f"{role}:{h}")
    plain[role] = k
env.write_text(
    f"FRAUD_API_KEYS={','.join(pairs)}\n"
    f"FRAUD_PSEUDONYM_KEY={secrets.token_hex(32)}\n"
    f"MLFLOW_ADMIN_PASSWORD={secrets.token_urlsafe(18)}\n"
    f"MLFLOW_FLASK_SECRET={secrets.token_hex(32)}\n"
)
env.chmod(0o600)
print("Wrote .env (chmod 600). Your API keys - store them in a password manager, they are not saved anywhere:")
for r, k in plain.items():
    print(f"  {r:10s} {k}")
print("MLflow login: admin / (MLFLOW_ADMIN_PASSWORD in .env)")
