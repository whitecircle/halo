# AWS Credentials (optional S3 datasets)

AWS is optional. Datasets default to the HuggingFace Hub and local paths, and the images build locally or pull anonymously from ECR Public ([Docker → Registry](docker.md#registry)). You need AWS only for datasets or checkpoints in your own S3 bucket, or images in your own ECR registry, and you bring the account, bucket and credentials.

## Credential resolution

The S3 utilities in `halo/data/sources/s3_client.py` build a `boto3.Session` with no explicit keys unless `aws_access_key_id` / `aws_secret_access_key` are passed, so credentials resolve through the standard boto3 chain, in order: the environment variables `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, `~/.aws/credentials`, `~/.aws/config` (an SSO session), then an instance or role profile. No region is hardcoded in Python.

Any standard AWS setup works. The two common ones:

- Access keys suit CI, remote pods and automation: set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION` as environment variables, or put `aws_access_key_id` and `aws_secret_access_key` in `~/.aws/credentials` and `region` in `~/.aws/config`, as `aws configure` does.
- AWS SSO: `aws configure sso` writes an `~/.aws/config` SSO session, and `aws sso login` refreshes it. On a headless machine use the legacy config format without `[sso-session]`, which forces the device-code flow: `aws sso login --no-browser` prints a URL and a user code to authorize from any device. The `[sso-session]` format redirects to a localhost URI that no headless machine can open.

Give dataset URIs as `s3://<your-bucket>/...`, or set `HALO_S3_DEFAULT_BUCKET=<your-bucket>` for key-only paths; a key-only path with no default bucket raises. Retries and the cache layout: [S3 utilities](../data/s3-utilities.md).

## Credentials inside the training container

Mount `~/.aws` and pass the repo-root `.env` with `--env-file`, since Halo does not load it on its own. It supplies `WANDB_API_KEY` and `HF_TOKEN`, and `AWS_DEFAULT_REGION` once you uncomment it with a value:

```bash
SCRATCH=/path/to/large/volume    # confirm its capacity with findmnt / df -h
docker run --rm --gpus all --env-file .env \
  -v "$(pwd)":/workspace -v "$SCRATCH:$SCRATCH" -v ~/.aws:/root/.aws -w /workspace \
  halo:blackwell bash -lc "..."
```

AWS credentials are never baked into the image. S3 datasets pre-cached under `$HALO_DATA_ROOT/s3_datasets` (keyed by `md5("<bucket>/<key>")`) load without a live AWS call.

## ECR (optional private image registry)

If you host the Docker image in your own ECR registry rather than building it locally, authenticate Docker to it. The token expires after 12 hours:

```bash
aws ecr get-login-password --region <region> | \
    docker login --username AWS --password-stdin \
    <your-account>.dkr.ecr.<region>.amazonaws.com
```

For a hands-off setup install `amazon-ecr-credential-helper` and add your registry to `~/.docker/config.json`. The helper refreshes tokens from your AWS credentials, so no manual `docker login` is needed:

```json
{
    "credHelpers": {
        "<your-account>.dkr.ecr.<region>.amazonaws.com": "ecr-login"
    }
}
```

To use ECR alongside Docker Hub, keep `credHelpers` for ECR and give Docker Hub a credential store too: `"credsStore": "pass"` or `secretservice` on Linux, `osxkeychain` on macOS. An `auths` block is the fallback for a registry with no helper: Docker writes it as base64 `username:password`, which anyone who can read the file recovers. Verify with `docker-credential-ecr-login list`. The VSCode Docker extension reads the same file, so it authenticates automatically once this is in place (reload the window after configuring).

## Remote machines

Remote pods (RunPod, SkyPilot, multi-node workers) have no access to a local SSO session. Give each node its own credentials: export `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION`, or copy `~/.aws/` with `scp -r ~/.aws/ worker-node:~/`. Then run the ECR login above if you pull from a private registry. SkyPilot forwards your local AWS credentials to its instances, and the shipped tasks take the image through `resources.image_id` rather than a `docker login` in `setup:` ([SkyPilot → Docker image](skypilot.md#docker-image)).

## Troubleshooting

| Error | Fix |
|-------|-----|
| `SSOTokenLoadError: The SSO session has expired` | `aws sso login` |
| ECR `unauthorized: authentication required` | Re-run `docker login`, or set up the credential helper |
| `NoCredentialsError: Unable to locate credentials` | Check the chain: `aws sts get-caller-identity`, `aws configure list` |
| `docker-credential-ecr-login: executable file not found` | `sudo apt-get install -y amazon-ecr-credential-helper` |
| `permission denied ... Docker daemon socket` | `sudo usermod -aG docker $USER` then `newgrp docker` |
| `ClientError: (AccessDenied)` on S3/ECR | Confirm the identity and its permissions: `aws sts get-caller-identity` |
| Headless SSO redirects to `http://127.0.0.1:...` | You are on the `[sso-session]` config format; switch to the legacy format so `aws sso login --no-browser` uses the device-code flow |

Never commit keys; keep `~/.aws/credentials` out of version control, rotate keys, and prefer SSO with least-privilege permissions.
