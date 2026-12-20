#!/bin/sh
# MLflow tracking UI + model registry behind basic authentication.
# Default permission is NO_PERMISSIONS: a logged-in user sees nothing until granted.
set -e
: "${MLFLOW_ADMIN_PASSWORD:?set MLFLOW_ADMIN_PASSWORD in .env}"
cat > /auth/basic_auth.ini <<INI
[mlflow]
default_permission = NO_PERMISSIONS
database_uri = sqlite:////auth/basic_auth.db
admin_username = admin
admin_password = ${MLFLOW_ADMIN_PASSWORD}
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
INI
export MLFLOW_AUTH_CONFIG_PATH=/auth/basic_auth.ini
exec mlflow server --app-name basic-auth --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:////state/mlflow.db --serve-artifacts --artifacts-destination /state/mlartifacts
