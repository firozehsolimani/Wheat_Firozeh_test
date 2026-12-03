# Codex chat in JupyterLab

Open a JupyterLab terminal in the directory containing `Codex_Chat.ipynb` and run:

```bash
bash setup.sh
```

Refresh JupyterLab, open **Codex_Chat.ipynb**, select a Python kernel, and run the launch cell with **Ctrl+Enter**. Restart a kernel that already loaded the previous version before you run the updated notebook. The chat uses your existing Codex CLI sign-in. Run `codex login status` in a terminal to check it and `codex login` to sign in.

Type in Persian, English, or both and click **Send**. Replies render Markdown and keep fenced code left-to-right. **Stop** interrupts the turn. Changes already made stay on disk.

## Settings

- **Model** lists the models that the installed Codex app-server advertises for the current sign-in and provider. **Reasoning** lists the selected model’s supported efforts. **Refresh models** reloads the catalog.
- **Sandbox** defaults to **Workspace write**. **Read only** restricts writes. **Full access** disables the Codex sandbox and requires you to acknowledge the warning before starting or resuming a chat. RenkuLab and managed restrictions continue to apply.
- **Approval policy** offers on-request, untrusted-command, and never approvals where the server allows them. **Never ask for approval** keeps the selected sandbox permissions in force. For reviewable requests from Codex, the chat shows the command, file diff, or requested permissions with options to approve, deny, or approve for the session where supported.
- **Working directory** starts at the Git root containing the launcher. Enter an absolute, `~`, or relative path and click **Change folder** to switch the workspace for new chats and the saved-chat picker.
- **Apply settings** starts a chat with the selected values. With a chat already open, **Apply & start new chat** starts a separate thread. The header shows the model, reasoning effort, sandbox, and approval policy confirmed by Codex. To apply settings to a saved conversation, choose the values in Settings and use **Resume chat…**.
- **Refresh account** loads account token activity and rate-limit windows when the sign-in supports them. The chat header shows context used and remaining from Codex’s most recent token snapshot. Activity below the chat shows tool and agent progress.

The notebook saves the selected model, reasoning effort, approval policy, and safe sandbox choice in `$XDG_CONFIG_HOME/jupyter-codex-chat/preferences.json` or `~/.config/jupyter-codex-chat/preferences.json`. Full access requires explicit selection after a restart. The preference file contains no credentials, working directory, or chat history.

## Chats and privacy

**New chat** opens a separate thread. Chats are ephemeral by default. Select **Save this chat in local Codex history** before starting a chat to make it resumable. **Resume chat…** lists up to 20 recent saved chats in the selected folder and displays up to 20 recent turns on resume. Codex retains the saved thread’s conversation context. **Compact context** asks Codex to summarize the thread. The existing messages remain visible in the notebook.

Local saved chats use the CLI’s history store. Keep that store and credentials outside Git. Leave **Save Jupyter widget state in notebooks** disabled, and clear notebook outputs before committing or sharing the launcher.

## Reuse and compatibility

Copy the source directory into another Git checkout and run setup from the copied folder. Leave `.deps` behind. If the kernel uses a different Python interpreter from the terminal, run `PYTHON=/path/to/kernel/python bash setup.sh`. If the launcher cannot find itself from the kernel’s starting folder, set `tool_dir_override` in the launch cell. Setup installs widget dependencies locally and places frontend assets in Jupyter’s user data directory.

Tested with JupyterLab 4, Python 3.12, and Codex CLI 0.164.0. The notebook uses the existing stdio [Codex app-server](https://developers.openai.com/codex/app-server). Older CLIs and different providers may expose fewer capabilities. The notebook reports unavailable endpoints and settings the server rejects. Named permission profiles, persistent approval rules, and other interactive tools are available through the CLI where supported.

The tested RenkuLab host blocks the Linux namespace used by the Codex sandbox for shell execution. The notebook reports this failure and keeps the selected sandbox policy. Shell commands and shell-based file operations need a host that can start the selected sandbox.
