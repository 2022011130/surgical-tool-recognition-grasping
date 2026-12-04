export default defineAppConfig({
  pages: [
    'pages/monitor/index',
    'pages/settings/index'
  ],
  window: {
    backgroundTextStyle: 'dark',
    navigationBarBackgroundColor: '#0D1117',
    navigationBarTitleText: 'PiPER 监控',
    navigationBarTextStyle: 'white',
    backgroundColor: '#0D1117'
  },
  tabBar: {
    color: '#8B949E',
    selectedColor: '#00D4FF',
    backgroundColor: '#0D1117',
    borderStyle: 'black',
    list: [
      {
        pagePath: 'pages/monitor/index',
        text: '监控',
        iconPath: 'assets/tabbar/monitor.svg',
        selectedIconPath: 'assets/tabbar/monitor-selected.svg'
      },
      {
        pagePath: 'pages/settings/index',
        text: '设置',
        iconPath: 'assets/tabbar/settings.svg',
        selectedIconPath: 'assets/tabbar/settings-selected.svg'
      }
    ]
  }
})
