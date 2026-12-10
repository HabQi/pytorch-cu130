# VS Code Markdown 预览与 PDF 导出迁移指南

本指南记录 2026 年 12 月 10 日从本机核对的配置。环境为 Windows、VS Code 1.141.0、Markdown Preview Enhanced 0.8.39。PDF 通过 Microsoft Edge 的 Chromium 内核生成，扩展菜单显示为 **Chrome (Puppeteer)**。

## 1. 安装扩展并定位配置

在目标电脑安装 **Markdown Preview Enhanced**（`shd101wyy.markdown-preview-enhanced`），准备 Edge 或 Chrome，并确认系统有 Times New Roman 和宋体（SimSun）。如需复现本文的扩展文件修改，先确认目标扩展版本，本文中的构建产物对应 **0.8.39**。

| 文件 | 如何定位 |
| --- | --- |
| VS Code 用户 `settings.json` | 命令面板运行 **Preferences: Open User Settings (JSON)**，打开目标电脑上当前配置文件的设置 |
| Crossnote 用户 `style.less` | 命令面板运行 **Markdown Preview Enhanced: Customize CSS (Global)**，Windows 默认路径为 `%USERPROFILE%\.crossnote\style.less` |
| Crossnote 其他用户文件 | 与 `style.less` 同目录。Windows 默认目录为 `%USERPROFILE%\.crossnote`，macOS 和 Linux 通常为 `~/.crossnote` |
| 扩展安装文件 | 默认位于 `~/.vscode/extensions/shd101wyy.markdown-preview-enhanced-<版本>`。Windows 的 `~` 对应 `%USERPROFILE%` |

Windows 的默认用户设置目录为 `%APPDATA%\Code\User`。如果使用了其他 VS Code 配置文件，用命令面板定位当前配置文件。迁移后也要检查目标工作区的 `.vscode/settings.json` 或 `.code-workspace`，这些设置可能覆盖用户配置。本仓库核对时没有这两种工作区设置文件。

本机还装有以下 Markdown 和 PDF 扩展，用户设置中没有为它们单独配置参数。需要复现同一套编辑或阅读工具时，可按 ID 安装。

| 扩展 ID | 本机版本 |
| --- | --- |
| `yzhang.markdown-all-in-one` | 3.6.3 |
| `koehlma.markdown-math` | 0.1.0 |
| `metrosoft-application.markdown-image-resize-viewer` | 1.0.2 |
| `yzane.markdown-pdf` | 2.2.0 |
| `tomoki1207.pdf` | 1.2.2 |

本文的导出入口属于 Markdown Preview Enhanced。单独安装的 `yzane.markdown-pdf` 提供另一套导出命令。

## 2. 合并 VS Code 用户设置

以下是本机 Markdown 预览、图片粘贴与 PDF 导出相关的完整用户设置。复制所需键到目标 `settings.json` 的最外层。已有 `workbench.editorAssociations` 或 `markdown.copyFiles.destination` 时，在相应对象内合并对应项。

```json
{
  "workbench.editorAssociations": {
    "*.md": "markdown-preview-enhanced"
  },
  "markdown-preview-enhanced.mathRenderingOption": "MathJax",
  "markdown-preview-enhanced.mathInlineDelimiters": [
    ["\\(", "\\)"],
    ["$", "$"]
  ],
  "markdown-preview-enhanced.mathBlockDelimiters": [
    ["$$", "$$"],
    ["\\[", "\\]"]
  ],
  "markdown-preview-enhanced.revealjsTheme": "white.css",
  "markdown-preview-enhanced.enablePreviewZenMode": false,
  "markdown-preview-enhanced.chromePath": "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "markdown-preview-enhanced.puppeteerWaitForTimeout": 3000,
  "markdown-preview-enhanced.printBackground": true,
  "markdown.copyFiles.destination": {
    "**/*": "images/"
  },
  "markdown-preview-enhanced.previewTheme": "github-light.css",
  "markdown-preview-enhanced.previewColorScheme": "selectedPreviewTheme",
  "markdown-preview-enhanced.codeBlockTheme": "auto.css"
}
```

- `workbench.editorAssociations` 让 `.md` 默认在增强预览中打开。临时编辑源码时，可以右键选 **Reopen Editor With… → Text Editor**。
- `markdown.copyFiles.destination` 是 VS Code 内置 Markdown 功能，控制在源码编辑器粘贴或拖入图片时的保存目录。论文插图仍按仓库约定放在 `<论文名>_译文图像/`，在稿件里用相对路径链接。
- `chromePath` 要替换成目标电脑上实际存在的 Edge 或 Chrome 可执行文件路径。JSON 中 Windows 路径的每个反斜杠写成 `\\`。macOS 或 Linux 请填写对应平台的浏览器可执行文件路径。
- `puppeteerWaitForTimeout` 设为 3000 毫秒。MathJax 默认从网络加载，公式较多时先等预览里的公式显示完整再导出。0.8.39 默认的 `mathjaxScriptSrc` 为 `https://cdn.jsdelivr.net/npm/mathjax@4/tex-mml-chtml.js`，本机沿用该默认值。
- `printBackground` 保留主题背景。`previewColorScheme` 设为 `selectedPreviewTheme`，以 `previewTheme` 选定的主题控制预览。亮色使用 `github-light.css`，需要暗色时可改成 `github-dark.css`。`codeBlockTheme` 保持 `auto.css`，`revealjsTheme` 设置的是幻灯片主题。
- 行内公式使用 `$…$` 或 `\(…\)`，独立公式使用 `$$…$$` 或 `\[…\]`。根据本仓库约定，上标文献引用写成 `<sup>[&#91;13&#93;](#ref-13)</sup>`，方括号用 HTML 实体，避免被 MathJax 当作公式分隔符。

## 3. 迁移 Crossnote 全局样式

把下面的完整样式合并到全局 `style.less`。如有同一页面或打印颜色的旧规则，更新原规则，避免互相覆盖。

```less
.markdown-preview.markdown-preview {
  font-family: 'Times New Roman', 'SimSun', '宋体', serif;
}

@media screen {
  .markdown-preview.markdown-preview {
    --mpe-text-color: #000000;
    color: var(--mpe-text-color) !important;
  }

  html:has(link[href*="preview_theme/atom-dark.css"]) .markdown-preview.markdown-preview,
  html:has(link[href*="preview_theme/atom-material.css"]) .markdown-preview.markdown-preview,
  html:has(link[href*="preview_theme/github-dark.css"]) .markdown-preview.markdown-preview,
  html:has(link[href*="preview_theme/monokai.css"]) .markdown-preview.markdown-preview,
  html:has(link[href*="preview_theme/night.css"]) .markdown-preview.markdown-preview,
  html:has(link[href*="preview_theme/one-dark.css"]) .markdown-preview.markdown-preview,
  html:has(link[href*="preview_theme/solarized-dark.css"]) .markdown-preview.markdown-preview {
    --mpe-text-color: #ffffff;
  }

  .markdown-preview.markdown-preview *,
  .markdown-preview.markdown-preview *::before,
  .markdown-preview.markdown-preview *::after {
    color: var(--mpe-text-color) !important;
  }

  .markdown-preview.markdown-preview blockquote,
  .markdown-preview.markdown-preview h6,
  .markdown-preview.markdown-preview del {
    opacity: 1 !important;
  }

  .markdown-preview.markdown-preview svg text,
  .markdown-preview.markdown-preview svg tspan {
    fill: var(--mpe-text-color) !important;
  }
}


/* Match PDF text to the rendered preview theme. */
@media print {
  html body .markdown-preview.markdown-preview,
  html body .markdown-preview.markdown-preview *,
  html body .markdown-preview.markdown-preview *::before,
  html body .markdown-preview.markdown-preview *::after {
    color: var(--mpe-print-text-color, #000000) !important;
    -webkit-text-fill-color: var(--mpe-print-text-color, #000000) !important;
    text-shadow: none !important;
  }

  html body .markdown-preview.markdown-preview,
  html body .markdown-preview.markdown-preview *:not(img):not(svg):not(svg *) {
    opacity: 1 !important;
  }

  html body .markdown-preview.markdown-preview svg text,
  html body .markdown-preview.markdown-preview svg tspan {
    fill: var(--mpe-print-text-color, #000000) !important;
    fill-opacity: 1 !important;
    opacity: 1 !important;
  }

  html body .markdown-preview.markdown-preview {
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }
}
```

字体规则放在媒体查询之外，预览和打印共用。代码和公式沿用各自的字体，位图保留原有颜色。屏幕预览的颜色由 `@media screen` 决定，PDF 打印颜色由 `@media print` 和下一节的主题变量决定。

本机的 `config.js` 使用以下配置。目标电脑已有公式宏或 Mermaid 定制时，可按需合并相应对象。`parser.js` 的两个钩子都原样返回内容，`head.html` 只有空白事件处理模板。

```javascript
({
  katexConfig: { macros: {} },
  mathjaxConfig: {
    tex: {},
    options: { enableEnrichment: false },
    loader: {},
  },
  mermaidConfig: { startOnLoad: false },
})
```

## 4. 恢复主题的打印颜色和纸张背景

以下修改位于扩展安装目录的 `crossnote/styles/preview_theme/`。先备份要改的主题 CSS。只迁移当前亮色主题时，应用 `github-light.css` 一项即可。要复现全部主题，用下列清单逐一设置。已有同名变量或同用途的 `@page` 规则时，更新原规则。

### 亮色及其他主题

本机为 `atom-light.css`、`github-light.css`、`gothic.css`、`medium.css`、`newsprint.css`、`none.css`、`one-light.css`、`solarized-light.css`、`vscode.css` 和 `vue.css` 设置了黑字。把下面的变量加到相应文件末尾。

```css
html body { --mpe-print-text-color: #000000; }
```

扩展目录里的 `github.css` 是空文件，保持安装时的状态。

### 暗色主题

暗色主题使用白字，`@page` 背景覆盖 PDF 页边距区域的白底。下面是 `github-dark.css` 文件末尾的两条规则。

```css
html body { --mpe-print-text-color: #ffffff; }
@page { background-color: #24292e; }
```

| 暗色主题文件 | `@page` 背景 |
| --- | --- |
| `atom-dark.css` | `#1d1f21` |
| `atom-material.css` | `#263238` |
| `github-dark.css` | `#24292e` |
| `monokai.css` | `#282828` |
| `night.css` | `#363b40` |
| `one-dark.css` | `#272b33` |
| `solarized-dark.css` | `#002b36` |

把变量放在主题 CSS 中，能让导出 HTML 内联主题时仍携带正确的打印颜色。普通文档的 Puppeteer 导出默认四边留 1 厘米，背景规则保留原有留白。文档的 `chrome` / `puppeteer` front matter 可覆盖导出参数，演示文稿也有自己的分页方式。

## 5. 按需恢复扩展安装文件补丁

### 中文路径图片导出

先用带中文目录或文件名的本地图片试导出。若预览正常、PDF 缺图，且导出文件 URL 出现 `%25E8` 这类重复编码，核对 `out/native/extension.js` 中的文件 URL 转换。修改前备份该文件。

下面是本机 0.8.39 已验证的实现，按可读格式展开。确认目标代码中的函数作用与调用一致后，再替换对应函数。

```javascript
function dd(e, t) {
  if (Z1e && t) return Z1e(e, t);

  if (e.startsWith("file://")) {
    return e.replace(/^file:\/+/, "file:///");
  }

  try {
    const decoded = decodeURIComponent(e);
    if (!require("fs").existsSync(e) && require("fs").existsSync(decoded)) {
      e = decoded;
    }
  } catch {}

  return (0, R5e.pathToFileURL)(e).href;
}
```

函数沿用已有的 `file://` URL，并在原始路径不存在、解码后路径确实存在时采用解码路径，再转换成文件 URL。`dd`、`Z1e` 和 `R5e` 是 0.8.39 原生端构建产物中的名称。其他版本先试导出，仍有问题时再定位实际函数。修改后可用 `node --check` 检查 `extension.js` 的语法。

### 预览标签名称

本机的原生端预览标签只显示 Markdown 文件名。若要复现这一外观，0.8.39 的 `out/native/extension.js` 中，创建 `markdown-preview-enhanced` Webview 和更新 `u.title` 的两个位置都使用 `${J3.basename(t.fsPath)}` 作为标题内容。可保留目标版本的取文件名表达式，将其中的 `Preview` 前缀删去。这项调整只影响标签名称。

## 6. 在目标电脑验证

1. 保存配置后运行 **Developer: Reload Window**。
2. 在 Markdown Preview Enhanced 中打开 [3DGS 译稿](../3DGS_中文翻译.md)，检查图 1 的编号显示为行内上标，且点击编号能跳到参考文献。检查中文路径图片、行内公式和多行公式。
3. 等图片和公式显示完整，在预览中右键选择 **导出 → Chrome (Puppeteer) → PDF**。打开新导出的 PDF，核对字体、图片、公式和参考文献链接。
4. 若需要暗色 PDF，将 `previewTheme` 改为 `github-dark.css` 再导出一次，核对正文为白色，页边距背景为 `#24292e`。确认后可切回当前配置的 `github-light.css`。

2026 年 10 月曾用 `Transformer_中文翻译.md` 验证亮、暗两种主题。两份 PDF 均为 21 页且含 5 张图片，正文嵌入了 SimSun 和 Times New Roman，亮色文字为 `#000000`，暗色文字为 `#ffffff`。暗色纸张边缘与 `#24292e` 背景一致，当时的 HTML 导出中有 202 处公式完成渲染。

迁移时可备份相关 `settings.json` 设置、`.crossnote/style.less` 和自定义的 `.crossnote/config.js`。扩展升级或重装可能覆盖主题 CSS 与 `extension.js`，升级后先试导出，再按实际结果恢复相应修改。
