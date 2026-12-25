# AWS deployment

The Docker image serves both the API and production frontend. Build it after training so the versioned artifact is included. This runbook is unverified against an AWS account.

Use the [Fargate task definition template](ecs-task-definition.json) and replace its deployment-specific tokens before registering it.

1. Train and evaluate on trusted CPU compute, run the test suite, and archive the MLflow run and evaluation JSON. Use a signed, immutable ECR image tag corresponding to the active model ID.
2. Push the image to a private Amazon ECR repository. Create an ECS Fargate service on x86_64 Linux, starting with 2 vCPU and 4 GB memory. Set the container port to 8000.
3. Provision private Amazon RDS for PostgreSQL with an encrypted volume and backups. Store the full SQLAlchemy PostgreSQL connection URL in Secrets Manager. Inject it as `DATABASE_URL`. Include `sslmode=require` and URL-encode database credentials.
4. Use a private ECS subnet and security groups permitting only load-balancer-to-task and task-to-RDS traffic. Put HTTPS on an Application Load Balancer and restrict access to approved users with ALB authentication and network controls. The app assumes trusted demo users. Add role-based access before sharing settings and labeling with different user groups.
5. Send logs to CloudWatch and configure an ALB target health check at `/api/health`. Before promotion, verify the response reports `model_ready: true`, then test scoring, storage, explanations and report download. A new task definition revision using the previous image digest allows rollback.
6. For remote experiment tracking, use a separate MLflow service with an authenticated tracking endpoint, PostgreSQL backing store and an S3 artifact location. Inject `MLFLOW_TRACKING_URI` into training and grant the training role access only to the artifact prefix.

AWS services can incur charges. Running CreditLens locally requires no cloud service. [ECS Fargate](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html) · [ECS Secrets Manager integration](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/secrets-envvar-secrets-manager.html)
