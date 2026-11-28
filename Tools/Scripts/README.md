# 构建与文档脚本

本目录集中存放仓库级脚本，根目录只保留项目入口文件。

| 脚本 | 用途 | 常用命令 |
|------|------|----------|
| `sync-readme-languages.ps1` | 按 `readme-languages.json` 生成各 README 的语言切换行 | `pwsh -File Tools/Scripts/sync-readme-languages.ps1 -Check` |
| `sync-readme-package.ps1` | 从 `README.md` 生成 `README.nuget.md`，并校验 `PackageReadmeFile` | `pwsh -File Tools/Scripts/sync-readme-package.ps1 -Check` |
| `check-readmes.ps1` | 校验各 README 的标题数、代码围栏、链接数、locales 徽章、翻译说明与英文标题残留 | `pwsh -File Tools/Scripts/check-readmes.ps1` |

## 使用说明

```powershell
# 生成语言切换行与 README.nuget.md（改动 README 后执行）
pwsh -File Tools/Scripts/sync-readme-languages.ps1
pwsh -File Tools/Scripts/sync-readme-package.ps1

# 校验（CI 使用，等同于 readme.yml 的三步）
pwsh -File Tools/Scripts/sync-readme-languages.ps1 -Check
pwsh -File Tools/Scripts/sync-readme-package.ps1 -Check
pwsh -File Tools/Scripts/check-readmes.ps1
```

- 语言切换行与 `README.nuget.md` 都是生成物，**只改数据源不改产物**。
- 新增语种：先登记 `readme-languages.json`，再补 `README.xx.md`，最后运行脚本生成切换行。
- `check-readmes.ps1` 要求各语种 README 与 `README.md` 的标题数、代码围栏数一致，链接数允许 ±1。
