<template>
  <AppHeader />
  <main class="main-content">
    <router-view />
  </main>
</template>

<script setup lang="ts">
import AppHeader from '@/components/layout/AppHeader.vue'
</script>

<style scoped>
.main-content {
  flex: 1;
  overflow: hidden;
}
</style>
