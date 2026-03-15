import { defineStore } from 'pinia'
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'

export const useLocaleStore = defineStore('locale', () => {
  const currentLocale = ref(localStorage.getItem('locale') || 'en-US')

  function setLocale(locale: string) {
    currentLocale.value = locale
    localStorage.setItem('locale', locale)
  }

  function toggleLocale() {
    const next = currentLocale.value === 'en-US' ? 'zh-CN' : 'en-US'
    setLocale(next)
  }

  return { currentLocale, setLocale, toggleLocale }
})
