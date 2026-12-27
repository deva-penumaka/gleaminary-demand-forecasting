from playwright.sync_api import sync_playwright
from pathlib import Path
import csv
with sync_playwright() as w:
 b=w.chromium.launch(executable_path=__import__('os').getenv('CHROME_BIN'))
 page=b.new_page(viewport={'width':1280,'height':920})
 page.on('pageerror',lambda e:print(e))
 page.goto(Path('output/Gleaminary-Forecast.html').resolve().as_uri())
 print(page.locator('body').inner_text()[:650])
 for width in [1280,1024,768,390,320]:
  page.set_viewport_size({'width':width,'height':890})
  for idx in ['overview','caseBtn','b']:
   page.click('#'+idx)
   assert page.evaluate('document.documentElement.scrollWidth') <= width
   print(width,idx,page.evaluate('document.documentElement.scrollWidth'))
 page.click('#overview')
 for row in csv.DictReader(open('output/scores.csv')):
  page.select_option('#week',value='' if row['period']=='All weeks' else row['period'])
  page.locator('.score').filter(has_text=row['model']).click()
  assert abs(float(page.locator('.big').first.inner_text()[:-1])-float(row['wape_pct']))<.006
 page.click('text=Inspect June')
 assert '-9.60%' in page.locator('body').inner_text()
 for j in range(4):
  page.select_option('#group',index=j)
  assert 'NaN' not in page.locator('body').inner_text()
 with page.expect_download() as info:page.click('text=Export daily')
 assert len(open(info.value.path(),encoding='utf-8').readlines()) == 29
