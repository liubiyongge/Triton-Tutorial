<template>
  <button class="lang-switch" @click="toggle">
    <span class="lang-label">{{ currentLocale === 'zh-CN' ? '中文' : 'EN' }}</span>
    <span class="lang-divider">/</span>
    <span class="lang-alt">{{ currentLocale === 'zh-CN' ? 'EN' : '中文' }}</span>
  </button>
</template>

<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import { useLocaleStore } from '@/stores/locale'
import { computed } from 'vue'

const { locale } = useI18n()
const localeStore = useLocaleStore()

const currentLocale = computed(() => localeStore.currentLocale)

function toggle() {
  localeStore.toggleLocale()
  locale.value = localeStore.currentLocale
}
</script>

<style scoped>
.lang-switch {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 6px 12px;
  background: var(--bg-tertiary);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  color: var(--text-primary);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.2s;
}

.lang-switch:hover {
  background: var(--bg-hover);
  border-color: var(--border-light);
}

.lang-divider {
  color: var(--text-muted);
}

.lang-alt {
  color: var(--text-muted);
}
</style>
