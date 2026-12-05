# PolicyRAG phone demo on a Mac mini

This setup runs the executive PolicyRAG page and its AI model on the Mac mini. Tailscale Serve gives your phone an HTTPS address inside your private tailnet. The existing SalleQ route on HTTPS port 443 can remain in place; PolicyRAG uses HTTPS port 8443 and local port 8502.

## First setup on the Mac mini

In Terminal, install the two local tools if they are missing:

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v ollama || echo 'Install Ollama from https://ollama.com/download/mac'
export PATH="$HOME/.local/bin:$PATH"
```

Open the Ollama app once, then make sure a small local model is ready:

```bash
open -a Ollama
ollama pull qwen2.5:3b
ollama list
```

Clone the demo branch (or transfer and unpack the supplied `policyrag-exec-demo.tar.gz` archive):

```bash
mkdir -p "$HOME/Projects"
cd "$HOME/Projects"
git clone --branch demo-v2 https://github.com/mhydarali/policyrag.git policyrag
cd policyrag
```

If `policyrag` already exists, run `git -C "$HOME/Projects/policyrag" fetch origin demo-v2` and `git -C "$HOME/Projects/policyrag" switch demo-v2` instead.

## Start the app

In one Terminal window, from the PolicyRAG folder, run:

```bash
cd "$HOME/Projects/policyrag"
POLICYRAG_PUBLIC_ORIGIN='https://YOUR-MAC-MINI-NAME.YOUR-TAILNET.ts.net:8443' ./run-local.sh
```

Replace the HTTPS name with the Mac mini address shown by `tailscale serve status`. The first launch installs Python packages, downloads the embedding model, and builds a small index from the six fictional PDFs. Allow a few minutes and an internet connection the first time. Later launches reuse those local files. Keep this Terminal window and Ollama running during the meeting.

In a second Terminal window, add PolicyRAG to Tailscale Serve:

```bash
TAILSCALE_BE_CLI=1 /Applications/Tailscale.app/Contents/MacOS/Tailscale serve --bg --https=8443 8502
TAILSCALE_BE_CLI=1 /Applications/Tailscale.app/Contents/MacOS/Tailscale serve status
```

The status should show both the existing SalleQ route on port 443 and the new PolicyRAG route on port 8443. On the phone, turn on Tailscale and open `https://YOUR-MAC-MINI-NAME.YOUR-TAILNET.ts.net:8443/`. This is a private tailnet route; do not use Tailscale Funnel for this demo.

## Two-minute walkthrough

1. Open the default **AI and client data** question and tap **Find answer**. Point out that the answer combines the AI usage policy and client data handling standard, with numbered sources.
2. Expand **Inspect retrieved evidence** to show the exact passages, page, chunk, and similarity score. Explain that the model writes the short answer locally, after retrieval.
3. Choose **No supporting policy** and tap **Find answer**. The app refuses the cafeteria question because its best match is below the evidence threshold; no model call is made.

The **Direct excerpts** choice works without Ollama. The policies are synthetic. Citation IDs are checked against retrieved passages, but the app does not prove that every generated claim is supported; a person should review important answers.

## Updating the Mac mini

After new changes are pushed to `demo-v2`, run this on the Mac mini, then restart the PolicyRAG app Terminal window:

```bash
cd "$HOME/Projects/policyrag"
git pull --ff-only origin demo-v2
```

The Tailscale Serve route stays configured. You do not need to change SalleQ.

## If the phone page does not open

Check that Tailscale is connected on the phone and Mac mini, the PolicyRAG Terminal still shows Streamlit running, Ollama is open, and `tailscale serve status` includes the `8443` route. On the Mac mini, `curl -I http://127.0.0.1:8502` should return an HTTP response. If the page loads but says **Retrieval only**, check `ollama list` and restart Ollama.
