# The same Python environment on every node. Built with requirements/ as the context.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
COPY *.txt /requirements/
RUN pip install --no-cache-dir -r /requirements/ray.txt -r /requirements/pretrained.txt \
 && pip install --no-cache-dir --no-deps -r /requirements/moment.txt
ENV RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1
