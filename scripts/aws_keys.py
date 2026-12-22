"""Issue API keys for the AWS deployment.

Generates one key per requested role, stores only their SHA-256 hashes in the
stack's Secrets Manager secret (keeping the generated pseudonym key), and writes
the plain keys to a local file with mode 600 that is git-ignored. Nothing is
printed, so keys do not end up in terminal scrollback or CI logs.

    python scripts/aws_keys.py --stack FraudApi --roles caseworker admin
    gh secret set FRAUD_SMOKE_KEY < .aws-smoke-key     # caseworker key for the CI smoke test

The Lambda reads the secret at cold start; publish a new version (redeploy) or
wait for instances to recycle after issuing keys.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraudmlops.security import ROLE_PERMISSIONS, new_key  # noqa: E402


def stack_output(stack: str, key: str) -> str:
    outputs = boto3.client("cloudformation").describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outputs if o["OutputKey"] == key)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="FraudApi")
    ap.add_argument("--roles", nargs="+", default=["caseworker", "admin"], choices=sorted(ROLE_PERMISSIONS))
    ap.add_argument("--out", default=".aws-keys.json")
    ap.add_argument("--smoke-out", default=".aws-smoke-key")
    a = ap.parse_args()

    sm = boto3.client("secretsmanager")
    arn = stack_output(a.stack, "SecretArn")
    value = json.loads(sm.get_secret_value(SecretId=arn)["SecretString"])

    plain, hashes = {}, []
    for role in a.roles:
        k, h = new_key()
        plain[role] = k
        hashes.append(f"{role}:{h}")
    value["FRAUD_API_KEYS"] = ",".join(hashes)  # replaces (= rotates) all previous keys
    sm.put_secret_value(SecretId=arn, SecretString=json.dumps(value))

    for path, content in ((a.out, json.dumps(plain, indent=2)), (a.smoke_out, plain.get("caseworker", ""))):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(content)
    print(f"Stored {len(hashes)} key hashes in the stack secret; plain keys in {a.out} (mode 600).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
