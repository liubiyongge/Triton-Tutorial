<template>
  <header class="header">
    <div class="header-left">
      <router-link to="/" class="logo">
        <span class="logo-icon">&#9650;</span>
        <span class="logo-text">Triton Tutorial</span>
      </router-link>
      <nav class="nav">
        <router-link to="/tutorials" class="nav-link" active-class="active">
          {{ $t('nav.tutorials') }}
        </router-link>
        <router-link to="/practice" class="nav-link" active-class="active">
          {{ $t('nav.practice') }}
        </router-link>
        <router-link to="/quiz" class="nav-link" active-class="active">
          {{ $t('nav.quiz') }}
        </router-link>
      </nav>
    </div>
    <div class="header-right">
      <LanguageSwitch />
    </div>
  </header>
</template>

<script setup lang="ts">
import LanguageSwitch from '@/components/common/LanguageSwitch.vue'
</script>

<style scoped>
.header {
  height: var(--header-height);
  background: var(--bg-secondary);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 24px;
  flex-shrink: 0;
}

.header-left {
  display: flex;
  align-items: center;
  gap: 32px;
}

.logo {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--text-primary);
  font-weight: 700;
  font-size: 16px;
}

.logo:hover {
  color: var(--text-primary);
}

.logo-icon {
  color: var(--accent);
  font-size: 20px;
}

.nav {
  display: flex;
  gap: 4px;
}

.nav-link {
  padding: 6px 14px;
  border-radius: var(--radius);
  color: var(--text-secondary);
  font-size: 14px;
  font-weight: 500;
  transition: all 0.2s;
}

.nav-link:hover {
  color: var(--text-primary);
  background: var(--bg-hover);
}

.nav-link.active {
  color: var(--accent);
  background: var(--accent-light);
}

.header-right {
  display: flex;
  align-items: center;
  gap: 12px;
}
</style>
