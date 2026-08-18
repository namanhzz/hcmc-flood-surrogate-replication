FROM python:3.10.12-slim

WORKDIR /replication

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --no-cache-dir \
    numpy==1.26.4 \
    scipy==1.11.4 \
    scikit-learn==1.3.2 \
    pandas==2.1.4 \
    matplotlib==3.8.2 \
    joblib==1.3.2 \
    tqdm==4.66.1 \
    && python -m pip install --no-cache-dir --no-deps .

ENTRYPOINT ["hcmc-flood-replication"]
CMD ["scenarios"]

