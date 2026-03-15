# Triton Tutorial

An interactive online tutorial and practice platform for learning [OpenAI Triton](https://github.com/triton-lang/triton) GPU programming.

## Features

- **Tutorials**: 6 bilingual (EN/CN) chapters covering Triton fundamentals to advanced patterns, with interactive code blocks
- **Practice**: 6 LeetCode-style problems with online Monaco editor, real GPU execution, and test case validation
- **Code Execution**: Sandboxed backend that runs Triton kernels on a real GPU via subprocess isolation

## Requirements

- Python 3.10+
- Node.js 18+
- NVIDIA GPU with CUDA support
- PyTorch and Triton installed (`pip install torch triton`)

## Setup

```bash
# Install frontend dependencies
npm install

# Install backend dependencies
pip install fastapi uvicorn[standard] pyyaml python-frontmatter
```

## How to Run

```bash
# Terminal 1: Start the backend (port 8000)
cd backend && uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Start the frontend (port 5173)
npm run dev:frontend
```

Or run both concurrently:

```bash
npm run dev
```

Then open http://localhost:5173 in your browser.

## Project Structure

```
├── frontend/          # Vue 3 + Vite + TypeScript
│   └── src/
│       ├── views/     # Home, Tutorial, Practice pages
│       ├── components/# Editor, Markdown renderer, Result panel
│       ├── stores/    # Pinia stores (execution, locale)
│       ├── api/       # Axios API client
│       └── i18n/      # EN/CN translations
├── backend/           # FastAPI Python backend
│   ├── routers/       # API endpoints (tutorials, problems, execution)
│   ├── services/      # Executor, content loaders
│   └── sandbox/       # Code validator, runner templates
└── content/           # Tutorial markdown + practice problems
    ├── tutorials/     # zh-CN/ and en-US/ markdown files
    └── problems/      # 6 problems with templates, solutions, test cases
```
