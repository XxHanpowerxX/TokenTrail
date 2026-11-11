# App chat deletion test

One test chat was created in each app, collected, deleted in the app, and collected again. Times are Singapore time (UTC+8), 10 Nov 2026.

| Time | Event |
|---|---|
| 00:17 | Chats created in Ollama (`DELTEST-OLLAMA-5521`) and LM Studio (`DELTEST-LMS-5521`) |
| 00:18:25 | First collection (`with_chats/`) |
| 00:18:49 | Ollama chat deleted (from the Ollama app log) |
| about 00:18 to 00:19 | LM Studio chat deleted (noted by hand) |
| 00:19:36 | Second collection (`after_deletion/`) |

## What remained after deletion

| App | Chat list | Test code still on disk? | Record of the deletion |
|---|---|---|---|
| Ollama | 0 chats, 0 messages | **Yes**, in unused space inside `db.sqlite` | `app.log` shows the `DELETE` request and the chat ID |
| LM Studio | Chat file removed | No, not in the collected files | None found in the collected logs |

For LM Studio, only the app's own files were checked. The drive itself was not searched for the deleted file.

This is one chat per app. The collected files themselves go on the shared drive once it exists; the manifests here list them with their hashes.
