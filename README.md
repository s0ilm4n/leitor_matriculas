# JarbasAI 🐺

Repositório de backup do **Jarbas** — assistente digital pessoal.

## O que está aqui

```
backups/YYYY-MM-DD_HH-MM-SS/
├── config/        → Configurações do OpenClaw (openclaw.json, approvals)
├── memoria/       → Memória diária e memória de longo prazo (MEMORY.md)
├── scripts/       → Scripts úteis (bulksms.py, ocmail.py, backup_github.sh)
├── skills/        → Skills instalados (agent-email-patterns, email-for-ai-agents)
└── workspace/     → Código e ficheiros do workspace (plate_reader.py, etc.)
```

## Projetos

- **[Leitor de Matrículas](backups/*/workspace/plate_reader.py)** — Pipeline YOLO + PaddleOCR para leitura de matrículas europeias

## Automático

O backup corre via script em [`scripts/backup_github.sh`](scripts/backup_github.sh) — agendado por cron ou heartbeat.

---

> Este é o cérebro de backup do Jarbas. O código ativo está no servidor do João.
