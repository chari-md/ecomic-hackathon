#!/bin/bash

# Deployment script for Clarch Suite to VM
# Usage: ./deploy.sh [vm_user@vm_host] [deployment_method]
# Example: ./deploy.sh root@131.175.207.209 transfer

set -e

VM_HOST="${1:-root@131.175.207.209}"
METHOD="${2:-transfer}"
IMAGE_NAME="clarch-suite"
IMAGE_TAG="latest"

echo "🚀 Deploying Clarch Suite to $VM_HOST using method: $METHOD"

case $METHOD in
  "hub")
    echo "📦 Method 1: Deploy via Docker Hub"
    echo "Please set your Docker Hub username:"
    read -p "Docker Hub username: " DOCKER_USERNAME

    echo "🔨 Building image..."
    docker build -t $IMAGE_NAME:$IMAGE_TAG .

    echo "🏷️  Tagging image..."
    docker tag $IMAGE_NAME:$IMAGE_TAG $DOCKER_USERNAME/$IMAGE_NAME:$IMAGE_TAG

    echo "🔐 Logging in to Docker Hub..."
    docker login

    echo "⬆️  Pushing to Docker Hub..."
    docker push $DOCKER_USERNAME/$IMAGE_NAME:$IMAGE_TAG

    echo "📡 Deploying to VM..."
    ssh $VM_HOST << EOF
docker pull $DOCKER_USERNAME/$IMAGE_NAME:$IMAGE_TAG
docker stop $IMAGE_NAME 2>/dev/null || true
docker rm $IMAGE_NAME 2>/dev/null || true
docker run -d \\
  --name $IMAGE_NAME \\
  -p 80:7860 \\
  -e HF_TOKEN="\${HF_TOKEN}" \\
  -e GRADIO_SERVER_NAME="0.0.0.0" \\
  -e GRADIO_SERVER_PORT="7860" \\
  -e AWS_ACCESS_KEY_ID="\${AWS_ACCESS_KEY_ID}" \\
  -e AWS_SECRET_ACCESS_KEY="\${AWS_SECRET_ACCESS_KEY}" \\
  -e AWS_REGION="\${AWS_REGION:-eu-south-1}" \\
  -e AWS_S3_BUCKET="\${AWS_S3_BUCKET:-cin-mic-dpaas-prod}" \\
  -e AWS_S3_PREFIX="\${AWS_S3_PREFIX:-hackathon/sfida1-team3/}" \\
  --restart unless-stopped \\
  $DOCKER_USERNAME/$IMAGE_NAME:$IMAGE_TAG
echo "✅ Container started!"
docker ps | grep $IMAGE_NAME
EOF
    ;;

  "transfer")
    echo "📦 Method 2: Deploy via SSH Transfer"

    echo "🔨 Building image..."
    docker build -t $IMAGE_NAME:$IMAGE_TAG .

    echo "💾 Saving image to tar.gz..."
    docker save $IMAGE_NAME:$IMAGE_TAG | gzip > /tmp/$IMAGE_NAME.tar.gz

    echo "📤 Transferring to VM..."
    scp /tmp/$IMAGE_NAME.tar.gz $VM_HOST:/tmp/

    echo "📡 Deploying on VM..."
    ssh $VM_HOST << 'EOF'
echo "📥 Loading image..."
gunzip -c /tmp/clarch-suite.tar.gz | docker load

echo "🧹 Cleaning up old container..."
docker stop clarch-suite 2>/dev/null || true
docker rm clarch-suite 2>/dev/null || true

echo "🚀 Starting new container..."
docker run -d \
  --name clarch-suite \
  -p 80:7860 \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e GRADIO_SERVER_NAME="0.0.0.0" \
  -e GRADIO_SERVER_PORT="7860" \
  -e AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY_ID}" \
  -e AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY}" \
  -e AWS_REGION="${AWS_REGION:-eu-south-1}" \
  -e AWS_S3_BUCKET="${AWS_S3_BUCKET:-cin-mic-dpaas-prod}" \
  -e AWS_S3_PREFIX="${AWS_S3_PREFIX:-hackathon/sfida1-team3/}" \
  --restart unless-stopped \
  clarch-suite:latest

echo "✅ Container started!"
docker ps | grep clarch-suite

echo "📋 Checking logs..."
sleep 3
docker logs clarch-suite --tail 20
EOF

    echo "🧹 Cleaning up local tar file..."
    rm /tmp/$IMAGE_NAME.tar.gz
    ;;

  "compose")
    echo "📦 Method 3: Deploy with docker-compose"

    echo "📤 Transferring files to VM..."
    ssh $VM_HOST "mkdir -p ~/clarch-suite"
    scp docker-compose.yml Dockerfile requirements.txt app.py app_cv.py s3_utils.py $VM_HOST:~/clarch-suite/

    echo "🔐 Please enter your credentials:"
    read -sp "HF_TOKEN: " HF_TOKEN
    echo
    read -sp "AWS_ACCESS_KEY_ID: " AWS_ACCESS_KEY_ID
    echo
    read -sp "AWS_SECRET_ACCESS_KEY: " AWS_SECRET_ACCESS_KEY
    echo

    ssh $VM_HOST << EOF
cd ~/clarch-suite
cat > .env << ENVEOF
HF_TOKEN=$HF_TOKEN
GRADIO_SHARE=false
AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY
AWS_REGION=eu-south-1
AWS_S3_BUCKET=cin-mic-dpaas-prod
AWS_S3_PREFIX=hackathon/sfida1-team3/
ENVEOF

echo "🔨 Building and starting with docker-compose..."
docker-compose down 2>/dev/null || true
docker-compose up -d --build

echo "✅ Service started!"
docker-compose ps
docker-compose logs --tail 20
EOF
    ;;

  *)
    echo "❌ Unknown method: $METHOD"
    echo "Available methods: hub, transfer, compose"
    exit 1
    ;;
esac

echo ""
echo "✨ Deployment complete!"
echo "📍 Access your app at: http://131.175.207.209:80"
echo ""
echo "📊 To check status:"
echo "   ssh $VM_HOST 'docker logs -f clarch-suite'"
