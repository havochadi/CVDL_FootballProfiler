# TorchServe (GPU) with the one extra library the handler needs.
FROM pytorch/torchserve:latest-gpu
RUN pip install --no-cache-dir opencv-python-headless==4.10.0.84
COPY config.properties /home/model-server/config.properties
EXPOSE 8080 8081 8082
CMD ["serve"]
