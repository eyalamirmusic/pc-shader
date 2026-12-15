# Deploy

GitHub Pages publishes every push to `main`. Commit the intended changes, then run
`./scripts/deploy.sh` on `main` with `gh` signed in. It pushes the commit, waits for
Pages and checks the live emulator, magazine and social card. Uncommitted edits stay local.
