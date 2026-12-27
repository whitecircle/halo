# AWS Credentials (optional S3 datasets)

AWS is optional. Datasets come from the HuggingFace Hub and local paths by default, and the images can be built locally or pulled anonymously from ECR Public ([Docker → Registry](docker.md#registry)). You need AWS only if you want to use datasets or checkpoints in your own S3 bucket, or images in your own ECR registry, in which case you provide the account, bucket and credentials.

## Credential resolution

The S3 utilities in `halo/data/sources/s3_client.py` create a `boto3.Session`. If you don't pass `aws_access_key_id` / `aws_secret_access_key` yourself, the credentials come from the standard boto3 chain, in this order: the environment variables `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, `~/.aws/credentials`, `~/.aws/config` (an SSO session), and finally an instance or role profile. No region is hardcoded in Python.

Any standard AWS setup works. Here are two common options:

- Access keys work well for CI, remote pods and automation. Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION` as environment variables, or put `aws_access_key_id` and `aws_secret_access_key` in `~/.aws/credentials` and `region` in `~/.aws/config`, the way `aws configure` does.
- For AWS SSO, you can use `aws configure sso` to write an `~/.aws/config` SSO session, and `aws sso login` to refresh it. If you're on a headless machine, use the legacy config format without a `[sso-session]` section. This forces the device-code flow, where `aws sso login --no-browser` prints a URL and a user code that you can authorize from any device. The `[sso-session]` format redirects to a localhost URI, which no headless machine can open.

Write dataset URIs as `s3://<your-bucket>/...`, or set `HALO_S3_DEFAULT_BUCKET=<your-bucket>` and write key-only paths. A key-only path with no default bucket raises.

See [S3 utilities](../data/s3-utilities.md) for retries and how the cache is laid out.

## Credentials inside the training container

Mount `~/.aws` into the container, and pass it the `.env` file at the root of the repo with `--env-file`, because Halo does not load it itself. The file provides `WANDB_API_KEY` and `HF_TOKEN`, and `AWS_DEFAULT_REGION` once you uncomment it and set a value:

```bash
SCRATCH=/path/to/large/volume    # confirm its capacity with findmnt / df -h
docker run --rm --gpus all --env-file .env \
  -v "$(pwd)":/workspace -v "$SCRATCH:$SCRATCH" -v ~/.aws:/root/.aws -w /workspace \
  halo:blackwell bash -lc "..."
```

The image never contains AWS credentials. If you pre-cache S3 datasets under `$HALO_DATA_ROOT/s3_datasets` (keyed by `md5("<bucket>/<key>")`), they load without a live AWS call.

## ECR (optional private image registry)

If you use your own ECR registry for the Docker image, authenticate Docker to it. The token expires after 12
hours:

```bash
aws ecr get-login-password --region <region> | \
    docker login --username AWS --password-stdin \
    <your-account>.dkr.ecr.<region>.amazonaws.com
```

If you want this to work without any manual intervention, install `amazon-ecr-credential-helper` and add your registry to `~/.docker/config.json`. The helper refreshes the tokens from your AWS credentials, so there is no need to run `docker login` manually:

```json
{
    "credHelpers": {
        "<your-account>.dkr.ecr.<region>.amazonaws.com": "ecr-login"
    }
}
```

To use ECR together with Docker Hub, keep the `credHelpers` section for ECR and add a credential store for Docker Hub, either `"credsStore": "pass"` or `secretservice` on Linux, or `osxkeychain` on macOS. If you need to use a registry that doesn't have a helper, you can use an `auths` block instead, but Docker stores it as a base64 encoded `username:password`, so anyone who can read the file can decode the password.

You can verify your credentials with `docker-credential-ecr-login list`. The VSCode Docker extension reads the same file, so once this is set up it will log in automatically, after you reload the window.

## Remote machines

If you're launching remote pods (RunPod, SkyPilot, multi-node workers), you need to give each node its own credentials, because they have no access to your local SSO session. Either export `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_DEFAULT_REGION`, or copy your `~/.aws/` to each node with `scp -r ~/.aws/ worker-node:~/`. If you're pulling from a private registry, you then need to run the ECR login above.

SkyPilot forwards your local AWS credentials to its instances. The shipped tasks pull the image through `resources.image_id`, with no `docker login` in `setup:` ([SkyPilot → Docker image](skypilot.md#docker-image)).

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

Never commit keys, and keep `~/.aws/credentials` out of version control. Rotate keys and prefer SSO with least-privilege
permissions.
