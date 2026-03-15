<template>
  <div class="md-content" v-html="rendered"></div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import MarkdownIt from 'markdown-it'

const props = defineProps<{
  content: string
}>()

const emit = defineEmits<{
  'run-code': [code: string]
}>()

const md = new MarkdownIt({
  html: false,
  linkify: true,
  typographer: true,
  highlight(str: string, lang: string) {
    const escaped = str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')

    if (lang === 'triton-interactive') {
      const encoded = btoa(encodeURIComponent(str))
      return `<div class="interactive-block">` +
        `<pre class="code-block"><code class="language-python">${escaped}</code></pre>` +
        `<button class="try-btn" data-code="${encoded}">&#9654; Run This Code</button>` +
        `</div>`
    }
    return `<pre class="code-block"><code class="language-${lang || 'text'}">${escaped}</code></pre>`
  }
})

const rendered = computed(() => md.render(props.content))

function handleClick(e: Event) {
  const target = e.target as HTMLElement
  if (target.classList.contains('try-btn')) {
    const encoded = target.getAttribute('data-code')
    if (encoded) {
      const code = decodeURIComponent(atob(encoded))
      emit('run-code', code)
    }
  }
}

import { onMounted, onBeforeUnmount, ref } from 'vue'
const container = ref<HTMLElement>()

onMounted(() => {
  const el = document.querySelector('.md-content')
  el?.addEventListener('click', handleClick)
})

onBeforeUnmount(() => {
  const el = document.querySelector('.md-content')
  el?.removeEventListener('click', handleClick)
})
</script>

<style>
.md-content {
  font-size: 15px;
  line-height: 1.8;
  color: var(--text-primary);
}

.md-content h1 {
  font-size: 28px;
  font-weight: 700;
  margin-bottom: 16px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--border);
}

.md-content h2 {
  font-size: 22px;
  font-weight: 600;
  margin-top: 32px;
  margin-bottom: 12px;
}

.md-content h3 {
  font-size: 18px;
  font-weight: 600;
  margin-top: 24px;
  margin-bottom: 8px;
}

.md-content p {
  margin-bottom: 16px;
}

.md-content ul, .md-content ol {
  margin-bottom: 16px;
  padding-left: 24px;
}

.md-content li {
  margin-bottom: 4px;
}

.md-content blockquote {
  border-left: 3px solid var(--accent);
  padding: 8px 16px;
  margin: 16px 0;
  background: var(--accent-light);
  border-radius: 0 var(--radius) var(--radius) 0;
}

.md-content .code-block {
  margin-bottom: 16px;
  position: relative;
}

.md-content .interactive-block {
  position: relative;
  margin-bottom: 16px;
}

.md-content .interactive-block .code-block {
  margin-bottom: 0;
  border-bottom-left-radius: 0;
  border-bottom-right-radius: 0;
}

.md-content .try-btn {
  display: block;
  width: 100%;
  padding: 8px;
  background: var(--accent);
  color: white;
  border: none;
  border-radius: 0 0 var(--radius) var(--radius);
  cursor: pointer;
  font-size: 13px;
  font-weight: 500;
  font-family: var(--font-sans);
  transition: background 0.2s;
}

.md-content .try-btn:hover {
  background: var(--accent-hover);
}

.md-content table {
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 16px;
}

.md-content th, .md-content td {
  padding: 8px 12px;
  border: 1px solid var(--border);
  text-align: left;
}

.md-content th {
  background: var(--bg-tertiary);
  font-weight: 600;
}

.md-content strong {
  font-weight: 600;
}

.md-content img {
  max-width: 100%;
  border-radius: var(--radius);
}
</style>
