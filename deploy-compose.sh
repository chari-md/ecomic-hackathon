#!/bin/bash

# Docker Compose deployment script for Clarch Suite
# Usage: ./deploy-compose.sh [vm_user@vm_host] [hf_token]
# Example: ./deploy-compose.sh root@131.175.207.209 hf_xxxxx

set -e

VM_HOST="${1:-root@131.175.207.209}"
HF_TOKEN="${2}"
DEPLOY_DIR="~/clarch-deploy"

if [ -z "$HF_TOKEN" ]; then
    echo "⚠️  Warning: No HF_TOKEN provided"
    read -sp "Enter your HF_TOKEN (or press Enter to skip): " HF_TOKEN
    echo
fi

echo "🚀 Deploying Clarch Suite to $VM_HOST using docker-compose"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Step 1: Create deploy directory on VM
echo "📁 Creating deployment directory on VM..."
ssh $VM_HOST "mkdir -p $DEPLOY_DIR"

# Step 2: Transfer files
echo "📤 Transferring files to VM..."
scp Dockerfile docker-compose.yml requirements.txt app.py app_cv.py $VM_HOST:$DEPLOY_DIR/

# Step 3: Create .env file and deploy
echo "🔨 Building and deploying with docker-compose..."
ssh $VM_HOST << EOF
set -e

cd $DEPLOY_DIR

# Create .env file
cat > .env << ENVEOF
HF_TOKEN=$HF_TOKEN
GRADIO_SHARE=false
ENVEOF

echo "🔨 Building with docker-compose..."
docker-compose down 2>/dev/null || true
docker-compose up -d --build

echo "⏳ Waiting for service to start..."
sleep 8

echo "📋 Service status:"
docker-compose ps

echo ""
echo "🔥 Setting up firewall..."
# Try UFW first (Ubuntu/Debian)
if command -v ufw &> /dev/null; then
    echo "Using UFW..."
    sudo ufw allow 7860/tcp 2>/dev/null || echo "⚠️  Could not configure UFW (may need sudo)"
    sudo ufw status | grep 7860 || true
# Try firewalld (CentOS/RHEL)
elif command -v firewall-cmd &> /dev/null; then
    echo "Using firewalld..."
    sudo firewall-cmd --permanent --add-port=7860/tcp 2>/dev/null || echo "⚠️  Could not configure firewalld"
    sudo firewall-cmd --reload 2>/dev/null || true
    sudo firewall-cmd --list-ports | grep 7860 || true
else
    echo "⚠️  No firewall detected. Port may already be open."
fi

echo ""
echo "📊 Recent logs:"
docker-compose logs --tail 30

echo ""
echo "✅ Deployment complete!"
EOF

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✨ Deployment finished!"
echo ""
echo "📍 Access your app at:"
echo "   • http://131.175.207.209:7860"
echo ""
echo "🔍 Useful commands:"
echo "   • Check logs:    ssh $VM_HOST 'cd $DEPLOY_DIR && docker-compose logs -f'"
echo "   • Check status:  ssh $VM_HOST 'cd $DEPLOY_DIR && docker-compose ps'"
echo "   • Restart:       ssh $VM_HOST 'cd $DEPLOY_DIR && docker-compose restart'"
echo "   • Stop:          ssh $VM_HOST 'cd $DEPLOY_DIR && docker-compose down'"
echo "   • Update:        ./deploy-compose.sh $VM_HOST $HF_TOKEN"
echo ""

# Test connectivity
echo "🧪 Testing connectivity..."
sleep 3
HTTP_CODE=\$(curl -s -o /dev/null -w "%{http_code}" http://131.175.207.209:7860 || echo "000")
if [ "$HTTP_CODE" = "200" ] || [ "$HTTP_CODE" = "302" ]; then
    echo "✅ App is accessible at http://131.175.207.209:7860"
else
    echo "⚠️  Port 7860 returned code: $HTTP_CODE"
    echo "   The app may still be starting up. Wait 30 seconds and check manually."
    echo "   Or check logs: ssh $VM_HOST 'cd $DEPLOY_DIR && docker-compose logs -f'"
fi
