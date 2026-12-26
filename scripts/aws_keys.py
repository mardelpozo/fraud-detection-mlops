"""Issue API keys for the AWS deployment.

Generates one key per requested role and stores only their SHA-256 hashes, plus a
pseudonym key (kept if one exists), in an SSM Parameter Store SecureString named by
the stack's SecretParameter output. SecureString with the AWS-managed key is free;
CloudFormation cannot create SecureStrings, which is why this script writes it.
The plain keys go to a local file with mode 600 that is git-ignored. Nothing is
printed, so keys do not end up in terminal scrollback or CI logs.

    python scripts/aws_keys.py --stack FraudApi --roles caseworker admin
    gh secret set FRAUD_SMOKE_KEY < .aws-smoke-key     # caseworker key for the CI smoke test

The Lambda reads the parameter at cold start; the script then touches the
function's configuration so that the next request starts a fresh instance.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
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

    ssm = boto3.client("ssm")
    name = stack_output(a.stack, "SecretParameter")
    try:
        value = json.loads(ssm.get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"])
    except ssm.exceptions.ParameterNotFound:
        value = {}
    value.setdefault("FRAUD_PSEUDONYM_KEY", secrets.token_hex(32))

    plain, hashes = {}, []
    for role in a.roles:
        k, h = new_key()
        plain[role] = k
        hashes.append(f"{role}:{h}")
    value["FRAUD_API_KEYS"] = ",".join(hashes)  # replaces (= rotates) all previous keys
    ssm.put_parameter(Name=name, Value=json.dumps(value), Type="SecureString", Tier="Standard", Overwrite=True)

    # force a cold start so the new keys are loaded (the next cdk deploy resets this marker)
    lam, fn = boto3.client("lambda"), stack_output(a.stack, "FunctionName")
    env = lam.get_function_configuration(FunctionName=fn)["Environment"]["Variables"]
    env["FRAUD_KEYS_ROTATED"] = str(int(time.time()))
    lam.update_function_configuration(FunctionName=fn, Environment={"Variables": env})

    for path, content in ((a.out, json.dumps(plain, indent=2)), (a.smoke_out, plain.get("caseworker", ""))):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(content)
    print(f"Stored {len(hashes)} key hashes in {name}; plain keys in {a.out} (mode 600).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
