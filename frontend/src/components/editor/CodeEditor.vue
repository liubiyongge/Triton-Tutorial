<template>
  <div class="editor-root" ref="editorEl"></div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, watch, shallowRef } from 'vue'
import * as monaco from 'monaco-editor'

const props = withDefaults(defineProps<{
  modelValue: string
  height?: number
  readOnly?: boolean
}>(), {
  height: 0,
  readOnly: false
})

const emit = defineEmits<{
  'update:modelValue': [value: string]
  'run': []
}>()

const editorEl = ref<HTMLElement>()
const editor = shallowRef<monaco.editor.IStandaloneCodeEditor>()

onMounted(() => {
  if (!editorEl.value) return

  monaco.editor.defineTheme('triton-dark', {
    base: 'vs-dark',
    inherit: true,
    rules: [
      { token: 'keyword', foreground: 'c792ea' },
      { token: 'string', foreground: 'c3e88d' },
      { token: 'number', foreground: 'f78c6c' },
      { token: 'comment', foreground: '676e95', fontStyle: 'italic' },
      { token: 'type', foreground: 'ffcb6b' },
      { token: 'identifier', foreground: 'e0e0e0' }
    ],
    colors: {
      'editor.background': '#0f0f1a',
      'editor.foreground': '#e0e0e0',
      'editor.lineHighlightBackground': '#1a1a2e',
      'editorLineNumber.foreground': '#4a4a6a',
      'editorLineNumber.activeForeground': '#7c6ef0',
      'editor.selectionBackground': '#3a3a6a50',
      'editorCursor.foreground': '#7c6ef0'
    }
  })

  editor.value = monaco.editor.create(editorEl.value, {
    value: props.modelValue,
    language: 'python',
    theme: 'triton-dark',
    fontSize: 14,
    fontFamily: "'JetBrains Mono', 'Fira Code', monospace",
    minimap: { enabled: false },
    lineNumbers: 'on',
    scrollBeyondLastLine: false,
    automaticLayout: true,
    padding: { top: 12, bottom: 12 },
    renderLineHighlight: 'line',
    tabSize: 4,
    readOnly: props.readOnly,
    wordWrap: 'off',
    overviewRulerLanes: 0,
    hideCursorInOverviewRuler: true,
    overviewRulerBorder: false,
    scrollbar: {
      verticalScrollbarSize: 8,
      horizontalScrollbarSize: 8
    }
  })

  editor.value.onDidChangeModelContent(() => {
    const val = editor.value?.getValue() || ''
    emit('update:modelValue', val)
  })

  editor.value.addCommand(monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter, () => {
    emit('run')
  })
})

watch(() => props.modelValue, (val) => {
  if (editor.value && val !== editor.value.getValue()) {
    editor.value.setValue(val)
  }
})

onBeforeUnmount(() => {
  editor.value?.dispose()
})
</script>

<style scoped>
.editor-root {
  width: 100%;
  height: 100%;
}
</style>
