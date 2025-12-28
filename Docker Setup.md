# 🐳 Docker Setup for ViT-CIFAR10 Project

This guide will help you containerize and run your Vision Transformer application using Docker.

## 📋 Prerequisites

1. **Install Docker**: Download from [docker.com](https://www.docker.com/get-started)
2. **Install Docker Compose** (usually included with Docker Desktop)

Verify installation:
```bash
docker --version
docker-compose --version
```

## 📁 Required Files

Make sure you have these files in your project root:
- `Dockerfile` - Container configuration
- `docker-compose.yml` - Multi-container orchestration
- `.dockerignore` - Files to exclude from Docker build
- `requirements.txt` - Python dependencies
- `vit_demo_app.py` - Streamlit application
- `src/vit_cifar10_model.pth` - Trained model

## 🚀 Quick Start

### Option 1: Using Docker Compose (Recommended)

1. **Build and run the container**:
```bash
docker-compose up --build
```

2. **Access the app**:
Open your browser and go to: `http://localhost:8501`

3. **Stop the container**:
```bash
docker-compose down
```

### Option 2: Using Docker CLI

1. **Build the image**:
```bash
docker build -t vit-cifar10-app .
```

2. **Run the container**:
```bash
docker run -p 8501:8501 vit-cifar10-app
```

3. **Stop the container**:
```bash
docker stop <container_id>
```

## 🔧 Advanced Usage

### Run in Detached Mode (Background)
```bash
docker-compose up -d
```

### View Logs
```bash
docker-compose logs -f
```

### Rebuild After Changes
```bash
docker-compose up --build
```

### Execute Commands Inside Container
```bash
docker-compose exec vit-app bash
```

### Clean Up Everything
```bash
docker-compose down --volumes --remove-orphans
docker system prune -a
```

## 🎯 Project Structure for Docker

```
ViT-Implementation/
├── Dockerfile                    # Container definition
├── docker-compose.yml            # Docker Compose config
├── .dockerignore                 # Files to exclude
├── requirements.txt              # Python dependencies
├── vit_demo_app.py              # Streamlit app
├── README.md                     # Main documentation
├── src/
│   ├── vit_cifar10_model.pth    # Trained model
│   └── main.py
└── .venv/                        # (excluded by .dockerignore)
```

## 🔒 Environment Variables

You can add environment variables in `docker-compose.yml`:

```yaml
environment:
  - MODEL_PATH=src/vit_cifar10_model.pth
  - DEVICE=cpu  # or cuda
```

## 💾 Volume Mounting

The `docker-compose.yml` mounts the `src` directory, allowing you to:
- Update the model without rebuilding the container
- Make changes to source files during development

## 🐛 Troubleshooting

### Port Already in Use
```bash
# Change port in docker-compose.yml or use:
docker-compose up -p 8502:8501
```

### Container Won't Start
```bash
# Check logs
docker-compose logs

# Check if port is available
netstat -an | findstr :8501  # Windows
lsof -i :8501                # Mac/Linux
```

### Model Not Found
Make sure `src/vit_cifar10_model.pth` exists before building:
```bash
ls src/vit_cifar10_model.pth
```

### Out of Memory
Limit container memory in `docker-compose.yml`:
```yaml
deploy:
  resources:
    limits:
      memory: 4G
```

## 🚢 Deployment Options

### 1. Push to Docker Hub
```bash
# Tag your image
docker tag vit-cifar10-app yourusername/vit-cifar10-app:latest

# Push to Docker Hub
docker push yourusername/vit-cifar10-app:latest
```

### 2. Deploy to Cloud Platforms

**AWS ECS / Fargate**:
- Use the Dockerfile with AWS ECS
- Configure task definitions with 8501 port

**Google Cloud Run**:
```bash
gcloud run deploy vit-app --source . --port 8501
```

**Azure Container Instances**:
```bash
az container create --resource-group myResourceGroup \
  --name vit-app --image vit-cifar10-app \
  --ports 8501 --dns-name-label vit-demo
```

**Heroku**:
```bash
heroku container:push web -a your-app-name
heroku container:release web -a your-app-name
```

## 📊 Performance Considerations

### CPU vs GPU
- Current Dockerfile uses CPU-only version
- For GPU support, use `FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime`
- Add GPU resources in docker-compose.yml

### Image Size Optimization
- Current image: ~2-3 GB
- Use multi-stage builds to reduce size
- Use `python:3.10-slim` instead of full Python image

## 🔐 Security Best Practices

1. **Don't include sensitive data** in the image
2. **Use .dockerignore** to exclude unnecessary files
3. **Run as non-root user** (add to Dockerfile):
```dockerfile
RUN useradd -m -u 1000 appuser
USER appuser
```
4. **Keep base images updated**
5. **Scan for vulnerabilities**:
```bash
docker scan vit-cifar10-app
```

## 📝 Additional Configuration

### Custom Streamlit Config
Create `.streamlit/config.toml`:
```toml
[server]
port = 8501
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false
```

Then add to Dockerfile:
```dockerfile
COPY .streamlit/ /app/.streamlit/
```

## ✅ Verification

After starting the container, verify it's working:

1. **Check container status**:
```bash
docker-compose ps
```

2. **Check health**:
```bash
curl http://localhost:8501/_stcore/health
```

3. **Access the app**:
```bash
# Should return 200 OK
curl -I http://localhost:8501
```

## 🎓 Learning Resources

- [Docker Documentation](https://docs.docker.com/)
- [Streamlit Docker Deployment](https://docs.streamlit.io/knowledge-base/tutorials/deploy/docker)
- [Best practices for writing Dockerfiles](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/)

---

**Need help?** Open an issue or check the troubleshooting section above!