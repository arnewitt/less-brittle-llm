# Implementation TODO List

This document outlines the steps to implement the Less-Brittle-LLM service.

## Phase 1: Core Application Setup

- [ ] **1.1. Project Dependencies:** Add `fastapi`, `uvicorn[standard]`, and `httpx` to the `[project.dependencies]` section in `pyproject.toml`.
- [ ] **1.2. Basic FastAPI App:** In `src/main.py`, create a basic FastAPI application instance. Include a root `/` endpoint that returns a "Hello, World!" message to confirm the setup is working.
- [ ] **1.3. Run the App:** Use `uvicorn` to run the app and verify it's accessible.

## Phase 2: API Modeling

- [ ] **2.1. Define Pydantic Models:** In `src/models/openai.py`, define Pydantic models that mirror the OpenAI Chat Completion API structure.
    - [ ] `ChatMessage`: For messages with `role` and `content`.
    - [ ] `ChatCompletionRequest`: For the incoming request body, including standard fields (`model`, `messages`, etc.) and our custom fields (`n_requests`, `algo`).
    - [ ] `ChatCompletionResponse`: For the outgoing response body.
- [ ] **2.2. Update Endpoint:** In `src/main.py`, create the `/v1/chat/completions` endpoint. It should accept a `POST` request with the `ChatCompletionRequest` model and return a placeholder `ChatCompletionResponse`.

## Phase 3: LLM Client Service

- [ ] **3.1. Configure API Key:** Set up the application to securely read the OpenAI API key and target URL from environment variables.
- [ ] **3.2. Implement LLM Client:** In `src/services/llm_client.py`, create a function/class that:
    - [ ] Takes a `ChatCompletionRequest` and an API key as input.
    - [ ] Uses `httpx.AsyncClient` to send `n_requests` concurrent `POST` requests to the OpenAI-compatible endpoint.
    - [ ] Gathers all responses.
    - [ ] Returns the list of received `ChatCompletionResponse` objects.

## Phase 4: Response Selection Algorithm

- [ ] **4.1. Implement Majority Vote:** In `src/core/selection.py`, create a function `majority_vote(responses: list) -> ChatCompletionResponse`.
    - [ ] This function should count the occurrences of each unique `content` string in the `choices` of the responses.
    - [ ] It should return the response object that contains the most frequent content.

## Phase 5: Integration and Finalization

- [ ] **5.1. Integrate Services in Endpoint:** In the `/v1/chat/completions` endpoint in `src/main.py`:
    - [ ] Call the `llm_client` service to get the list of responses.
    - [ ] Call the appropriate selection algorithm from `src/core/selection.py` based on the `algo` parameter.
    - [ ] Return the selected `ChatCompletionResponse`.
- [ ] **5.2. Refine Dockerfile:** Test the Docker build (`docker build -t less-brittle-llm .`) and ensure the application runs correctly in a container.
- [ ] **5.3. Add Unit Tests:** Create a `tests/` directory and add initial tests for the `majority_vote` selection logic.

## Phase 6: Documentation

- [ ] **6.1. Update README:** Add instructions on how to run the application, configure environment variables, and use the API.
