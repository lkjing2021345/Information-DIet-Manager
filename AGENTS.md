# Project workflow

## Founding Principle (项目根基与最高初心)

> **"Manage the information you take in every day just like you manage your diet."**
> **（像管理日常饮食一样管理你每天摄入的信息。）**

- **Never drift from this core identity**: Information Diet Manager is an **information nutrition & digestion manager** for everyday life — NEVER turn it into a preachy study/work productivity-policing tool ("学习/效率监工软件"), a manual note-taking clone, or a rigid domain-blocking jail.
- **Judge intake by nutritional quality & digestion rhythm, never utilitarian topic bias**: Savouring a film essay, hobby guide, cultural story, or deep article is nourishing whole-food intake; rapid-bouncing through `<15s` algorithmic slop or rage-bait is ultra-processed empty calories / high-sodium intake regardless of category. Respect leisure, curiosity, and balanced appetite in every feature, metric, and line of copy.

## Engineering & Verification Rules

- Target: an open-source app that each user runs locally; prioritize Windows + Chrome and trustworthy statistics. Mark unvalidated analysis as experimental.
- Maintain the Spatial Liquid Glass frontend architecture: modular Vue components, specular frosted-glass surfaces, data-reactive ambient particle field, asymmetric Bento layout, Spotlight command palette (`Ctrl+K` / `⌘K`), segmented preferences modal, and right-side sliding detail drawer. Preserve truthful experimental labels, progressive disclosure of statistical provenance, and strict missing-data semantics (never invent metrics or bridge null gaps).
- After completing a coherent round of changes, run the relevant checks, inspect the staged diff, commit the intended changes, and push to this repository's `origin`. This is the owner's standing workflow request; follow any later instruction to defer a commit or push.
- Fetch before integrating or publishing. Preserve remote work and resolve overlapping changes deliberately; do not force-push shared history.
- Keep commits focused and describe the resulting behavior. Report the commit link, verification results, and material remaining limitations.
- Do not commit secrets, personal browsing databases, model downloads, local environments, or temporary browser/diagnostic artifacts. Use synthetic data and temporary databases for tests.
- Existing local audit materials in `docs/audit-2026-09-24/` describe an older baseline. Do not treat them as current verification or include their raw diagnostics in unrelated implementation commits.
- Frontend checks: `npm test` and `npm run build` in `frontend/`. Backend checks: `python -m pytest src/hyh/tests src/lsj/tests -q` from the root, using a suitable virtual environment. Separate static/fixture tests from actual model inference and extension end-to-end verification.
- Extension checks: `node --test chrome-extension/tests/*.test.cjs`; for collection, permissions, popup, or delivery changes also run `npm --prefix chrome-extension run test:e2e` after installing its locked dev dependencies and Playwright Chromium. Set `IDM_TEST_PYTHON` to the isolated Python test interpreter. Never use a personal browser profile or the tracked database for verification.
- Maintain direct Python inputs in `requirements-runtime.txt` / `requirements-test.txt`; install Windows CPython 3.12 AMD64 environments from the full hash locks in `requirements/locks/`, bootstrapping `installer.txt` first. Keep audit tools separate and verify installed/audited package sets with `scripts/verify_python_dependencies.py`. Model inference remains a separate, unverified environment. Report real browser tests, fixture tests, build warnings and GitHub CI results separately.
- For frontend authentication, requests, deletion, backup or recovery changes, also run `npm --prefix frontend run test:e2e` using the isolated Python interpreter and the locked Playwright dependency in `chrome-extension/`. Do not replace actual browser checks with mocked responses alone.
- Keep capability keys out of logs, URLs, frontend build variables, committed fixtures and screenshots. Synthetic test keys are allowed. The default database is per-user; never use the tracked legacy database as test input or output.
