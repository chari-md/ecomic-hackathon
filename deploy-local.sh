#!/bin/bash

# Local deployment script for Clarch Suite to VM
# This script transfers files, builds on VM, and deploys
# Usage: ./deploy-local.sh [vm_user@vm_host] [hf_token]
# Example: ./deploy-local.sh root@131.175.207.209 hf_xxxxx

set -e

VM_HOST="${1:-root@131.175.207.209}"
HF_TOKEN="${2}"
IMAGE_NAME="clarch-suite"
DEPLOY_DIR="~/clarch-deploy"

if [ -z "$HF_TOKEN" ]; then
    echo "⚠️  Warning: No HF_TOKEN provided"
    read -sp "Enter your HF_TOKEN (or press Enter to skip): " HF_TOKEN
    echo
fi

echo "🚀 Deploying Clarch Suite to $VM_HOST"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Step 1: Create deploy directory on VM
echo "📁 Creating deployment directory on VM..."
ssh $VM_HOST "mkdir -p $DEPLOY_DIR"

# Step 2: Transfer files
echo "📤 Transferring files to VM..."
scp Dockerfile docker-compose.yml requirements.txt app.py app_cv.py $VM_HOST:$DEPLOY_DIR/

# Step 3: Build and deploy on VM
echo "🔨 Building and deploying on VM..."
ssh $VM_HOST << EOF
set -e

cd $DEPLOY_DIR

echo "🔨 Building Docker image..."
docker build -t $IMAGE_NAME:latest .

echo "🧹 Stopping old container (if exists)..."
docker stop $IMAGE_NAME 2>/dev/null || true
docker rm $IMAGE_NAME 2>/dev/null || true

echo "🚀 Starting new container..."
docker run -d \\
  --name $IMAGE_NAME \\
  -p 80:7860 \\
  -p 7860:7860 \\
  -e HF_TOKEN="$HF_TOKEN" \\
  -e GRADIO_SERVER_NAME="0.0.0.0" \\
  -e GRADIO_SERVER_PORT="7860" \\
  --restart unless-stopped \\
  $IMAGE_NAME:latest

echo "⏳ Waiting for container to start..."
sleep 5

echo "📋 Container status:"
docker ps | grep $IMAGE_NAME || echo "❌ Container not found!"

echo ""
echo "🔥 Setting up firewall..."
# Try UFW first (Ubuntu/Debian)
if command -v ufw &> /dev/null; then
    echo "Using UFW..."
    sudo ufw allow 80/tcp 2>/dev/null || echo "⚠️  Could not configure UFW (may need sudo)"
    sudo ufw allow 7860/tcp 2>/dev/null || echo "⚠️  Could not configure UFW (may need sudo)"
    sudo ufw status
# Try firewalld (CentOS/RHEL)
elif command -v firewall-cmd &> /dev/null; then
    echo "Using firewalld..."
    sudo firewall-cmd --permanent --add-port=80/tcp 2>/dev/null || echo "⚠️  Could not configure firewalld (may need sudo)"
    sudo firewall-cmd --permanent --add-port=7860/tcp 2>/dev/null || echo "⚠️  Could not configure firewalld (may need sudo)"
    sudo firewall-cmd --reload 2>/dev/null || true
    sudo firewall-cmd --list-ports
else
    echo "⚠️  No firewall detected (ufw or firewalld). Ports may already be open."
fi

echo ""
echo "📊 Recent logs:"
docker logs $IMAGE_NAME --tail 30

echo ""
echo "✅ Deployment complete!"
EOF

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✨ Deployment finished!"
echo ""
echo "📍 Access your app at:"
echo "   • http://131.175.207.209:80"
echo "   • http://131.175.207.209:7860"
echo ""
echo "🔍 Useful commands:"
echo "   • Check logs:    ssh $VM_HOST 'docker logs -f $IMAGE_NAME'"
echo "   • Check status:  ssh $VM_HOST 'docker ps'"
echo "   • Restart:       ssh $VM_HOST 'docker restart $IMAGE_NAME'"
echo "   • Stop:          ssh $VM_HOST 'docker stop $IMAGE_NAME'"
echo ""

# Test connectivity
echo "🧪 Testing connectivity..."
sleep 3
if curl -s -o /dev/null -w "%{http_code}" http://131.175.207.209:80 | grep -q "200\|302\|301"; then
    echo "✅ Port 80 is accessible!"
else
    echo "⚠️  Port 80 may not be accessible yet. Wait a moment and try manually."
fi

if curl -s -o /dev/null -w "%{http_code}" http://131.175.207.209:7860 | grep -q "200\|302\|301"; then
    echo "✅ Port 7860 is accessible!"
else
    echo "⚠️  Port 7860 may not be accessible yet. Wait a moment and try manually."
fi
