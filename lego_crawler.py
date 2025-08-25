import asyncio
import json
import logging
import re
from datetime import datetime
from urllib.parse import urlparse, urljoin
from typing import Set, List, Dict, Any, Optional
import os
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup, Tag
import aiohttp
import xml.etree.ElementTree as ET
import hashlib

class LegoWebCrawler:
    """
    A web crawler designed to incrementally scrape LEGO product and informational data from specific regional websites,
    featuring dynamic configuration, page classification, and region-based storage.
    """
    def __init__(self, config_path: str):
        """
        Initializes the crawler with settings from a configuration file.
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        except FileNotFoundError:
            logging.critical(f"Configuration file not found at: {config_path}")
            raise
        except json.JSONDecodeError:
            logging.critical(f"Error decoding JSON from the configuration file: {config_path}")
            raise

        self.base_url = self.config['base_url']
        self.domain = urlparse(self.base_url).netloc
        self.selectors = self.config['selectors']
        self.timeouts = self.config['timeouts']
        self.region = self.config['region']
        self.allowed_paths = [f"/{self.region}{path.strip()}" for path in self.config.get('allowed_paths_in_region', [])]
        if f"/{self.region}/" not in self.allowed_paths:
            self.allowed_paths.append(f"/{self.region}/")

        self.visited_urls: Set[str] = set()
        self.scraped_data: List[Dict[str, Any]] = []
        self.browser = None
        self.context = None
        self.playwright = None

        self.output_dir = os.path.join('scraped_data', self.region)
        self.state_file_path = os.path.join(self.output_dir, 'scrape_state.json')
        os.makedirs(self.output_dir, exist_ok=True)

        self.scrape_state: Dict[str, str] = {}
        self.new_or_changed_count = 0
        self._setup_logging()

    def _setup_logging(self):
        """Configures logging for the crawler."""
        log_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        if logger.hasHandlers():
            logger.handlers.clear()
        
        log_dir = os.path.dirname(self.config.get("log_file", "logs/crawler.log"))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        
        file_handler = logging.FileHandler(self.config.get("log_file", "logs/crawler.log"), encoding='utf-8')
        file_handler.setFormatter(log_formatter)
        logger.addHandler(file_handler)
        
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(log_formatter)
        logger.addHandler(stream_handler)

    def _load_scrape_state(self):
        """Loads the last known state of scraped URLs and their content hashes."""
        try:
            with open(self.state_file_path, 'r', encoding='utf-8') as f:
                self.scrape_state = json.load(f)
            logging.info(f"Successfully loaded scrape state for {len(self.scrape_state)} URLs from {self.state_file_path}")
        except (FileNotFoundError, json.JSONDecodeError):
            logging.warning(f"No valid state file found for region '{self.region}'. Starting a fresh crawl.")
            self.scrape_state = {}

    def _save_scrape_state(self):
        """Saves the current state of scraped URLs and their hashes."""
        with open(self.state_file_path, 'w', encoding='utf-8') as f:
            json.dump(self.scrape_state, f, indent=2)
        logging.info(f"Successfully saved scrape state for {len(self.scrape_state)} URLs to {self.state_file_path}")

    def _get_content_hash(self, html_content: str) -> str:
        """Calculates the SHA-256 hash of the given HTML content."""
        return hashlib.sha256(html_content.encode('utf-8')).hexdigest()

    async def initialize_browser(self):
        """Initialize Playwright browser"""
        logging.info("Initializing browser...")
        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=True)
        self.context = await self.browser.new_context(
            user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        )
        logging.info("Browser initialized successfully.")

    async def cleanup(self):
        """Properly cleanup browser resources"""
        logging.info("Cleaning up browser resources...")
        if self.context: await self.context.close()
        if self.browser: await self.browser.close()
        if self.playwright: await self.playwright.stop()
        logging.info("Cleanup complete.")

    async def _fetch_and_parse_sitemap(self, session, sitemap_url: str) -> List[str]:
        """Recursively fetches and parses sitemaps, filtering by allowed paths."""
        all_urls = []
        logging.info(f"   -> Parsing sitemap/index: {sitemap_url}")
        try:
            async with session.get(sitemap_url) as response:
                if response.status != 200:
                    logging.warning(f"   - Failed to fetch {sitemap_url}, status: {response.status}")
                    return []
                content = await response.text()
                namespace = '{http://www.sitemaps.org/schemas/sitemap/0.9}'
                root = ET.fromstring(content)
                sitemap_links = [loc.text for loc in root.findall(f'{namespace}sitemap/{namespace}loc') if loc.text]
                if sitemap_links:
                    tasks = [self._fetch_and_parse_sitemap(session, link) for link in sitemap_links]
                    results = await asyncio.gather(*tasks)
                    for url_list in results:
                        all_urls.extend(url_list)
                url_entries = [
                    loc.text for loc in root.findall(f'{namespace}url/{namespace}loc')
                    if loc.text and any(path in loc.text for path in self.allowed_paths)
                ]
                if url_entries:
                    all_urls.extend(url_entries)
        except Exception as e:
            logging.error(f"   -> Error parsing sitemap {sitemap_url}: {e}")
        return all_urls

    async def get_sitemap_urls(self) -> List[str]:
        """Extracts URLs from the sitemap."""
        parsed_uri = urlparse(self.base_url)
        root_url = f"{parsed_uri.scheme}://{parsed_uri.netloc}"
        root_sitemap_url = f"{root_url}/sitemap.xml"
        try:
            async with aiohttp.ClientSession() as session:
                return await self._fetch_and_parse_sitemap(session, root_sitemap_url)
        except Exception as e:
            logging.error(f"A general error occurred while fetching sitemaps: {e}")
            return []
            
    def _classify_page(self, soup: BeautifulSoup, url: str) -> str:
        """Classifies the page type based on its content to guide data extraction."""
        scripts = soup.find_all('script', {'type': 'application/ld+json'})
        for script in scripts:
            try:
                data = json.loads(script.string)
                graph = data.get('@graph', [data])
                for item in graph:
                    if item.get('@type') == 'Product':
                        return 'product'
            except (json.JSONDecodeError, TypeError):
                continue
        
        if soup.select_one('[data-test="add-to-cart"], [data-test="add-to-bag"]'):
            return 'product'
        if any(keyword in url for keyword in ['/service/', '/legal-notice/', '/terms', '/policy']):
            return 'service'
        if '/about-us/' in url:
            return 'about-us'
        if soup.select_one('[data-test="product-grid"]'):
            return 'category'
            
        return 'unknown'

    def _extract_product_info_from_json_ld(self, soup: BeautifulSoup) -> Optional[Dict[str, Any]]:
        """Extracts product information from JSON-LD script tags, including new fields."""
        scripts = soup.find_all('script', {'type': 'application/ld+json'})
        for script in scripts:
            try:
                data = json.loads(script.string)
                graph = data.get('@graph', [data])
                for item in graph:
                    if item.get('@type') == 'Product':
                        # Initialize with None to ensure all fields are present
                        product_info = {
                            'name': None, 'description': None, 'product_id': None,
                            'price': None, 'currency': None, 'availability': None,
                            'customer_rating': None, 'product_theme': None
                        }
                        product_info['name'] = item.get('name')
                        product_info['description'] = item.get('description')
                        product_info['product_id'] = item.get('sku')
                        product_info['product_theme'] = item.get('category')

                        offers = item.get('offers', {})
                        if isinstance(offers, list):
                            offers = offers[0] if offers else {}
                        product_info['price'] = self._clean_and_extract_value(str(offers.get('price')), 'price')
                        product_info['currency'] = offers.get('priceCurrency')
                        # Schema.org availability is a URL, so we extract the final part
                        availability_schema = offers.get('availability', '')
                        if isinstance(availability_schema, str):
                            product_info['availability'] = availability_schema.split('/')[-1]

                        rating = item.get('aggregateRating')
                        if isinstance(rating, dict):
                            product_info['customer_rating'] = rating.get('ratingValue')

                        if product_info.get('name'):
                            logging.info(f"Successfully extracted product data from JSON-LD for '{product_info['name']}'")
                            return product_info
            except (json.JSONDecodeError, TypeError):
                continue
        return None

    def _extract_product_info_fallback(self, soup: BeautifulSoup) -> Dict[str, Any]:
        """Extracts product info using CSS selectors as a fallback, ensuring all fields are handled."""
        # Initialize all possible keys with None
        product_info = {key: None for key in self.selectors.keys()}

        for key, selectors in self.selectors.items():
            for selector in selectors:
                element = soup.select_one(selector)
                if element:
                    text = element.get_text(strip=True)
                    # Use the key from the config to decide on processing
                    if 'price' in key:
                        product_info['product_price'] = self._clean_and_extract_value(text, 'price')
                        currency_match = re.search(r'[₹$€£]', text)
                        product_info['currency'] = currency_match.group(0) if currency_match else None
                    elif key in ['pieces', 'age_range']:
                         product_info[key] = self._clean_and_extract_value(text, key)
                    elif key == 'customer_rating':
                         # Extract just the number from a string like "4.6 out of 5 stars"
                         product_info[key] = self._clean_and_extract_value(text, 'price') # 'price' type for float
                    else:
                        # For name, availability, theme, etc.
                        product_info[key] = text
                    break # Found a value for this key, move to the next key
        
        if any(product_info.values()):
            logging.info("Used CSS selectors as a fallback to extract product data.")
        
        return product_info

    def _extract_content(self, soup: BeautifulSoup, page_type: str) -> Dict[str, Any]:
        """Extract meaningful content based on the page type."""
        content = {}
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()

        main_content = soup.find('main') or soup.find('div', {'id': 'main'}) or soup.body
        if not main_content:
             return content

        if page_type == 'product':
            product_data = self._extract_product_info_from_json_ld(soup)
            if not product_data:
                product_data = self._extract_product_info_fallback(main_content)
            if product_data:
                content['product_details'] = product_data
        
        content['main_text'] = self._clean_text(main_content.get_text())
        content['links'] = self._extract_links(main_content)
        
        return content

    async def scrape_page(self, url: str) -> Optional[Dict[str, Any]]:
        """Scrapes a single page, checking for content changes before parsing."""
        if url in self.visited_urls:
            return None
        page = None
        try:
            page = await self.context.new_page()
            await page.goto(url, wait_until='networkidle', timeout=self.timeouts['navigation'])
            await page.wait_for_timeout(self.timeouts['dynamic_content'])
            html_content = await page.content()
            
            new_hash = self._get_content_hash(html_content)
            if new_hash == self.scrape_state.get(url):
                self.visited_urls.add(url)
                logging.info(f"Content unchanged, skipping parsing for: {url}")
                return None
                
            self.visited_urls.add(url)
            logging.info(f"Content changed or new, parsing: {url}")
            self.new_or_changed_count += 1
            soup = BeautifulSoup(html_content, 'html.parser')

            page_type = self._classify_page(soup, url)

            page_data = {
                'url': url,
                'title': await page.title(),
                'page_type': page_type,
                'content': self._extract_content(soup, page_type),
                'scraped_at': datetime.now().isoformat()
            }
            self.scrape_state[url] = new_hash
            return page_data
        except Exception as e:
            self.visited_urls.add(url)
            logging.error(f"An unexpected error occurred scraping {url}: {e}")
            return None
        finally:
            if page:
                await page.close()

    async def crawl_website(self):
        """Main crawling method using a hybrid strategy with geographic filtering."""
        self._load_scrape_state()
        await self.initialize_browser()
        
        workers = []
        try:
            queue = asyncio.Queue()
            queued_urls = set()

            def enqueue_url(url: str):
                full_url = urljoin(self.base_url, url)
                parsed_url = urlparse(full_url)
                
                is_valid_domain = self.domain in parsed_url.netloc
                is_valid_path = any(path in parsed_url.path for path in self.allowed_paths)
                
                if is_valid_domain and is_valid_path and full_url not in queued_urls:
                    queue.put_nowait(full_url)
                    queued_urls.add(full_url)
                elif not is_valid_path and is_valid_domain and full_url not in queued_urls:
                    logging.debug(f"Skipping URL from invalid path or region: {full_url}")

            logging.info(f"Fetching sitemap URLs to seed the queue for region '{self.region}'...")
            sitemap_urls = await self.get_sitemap_urls()
            for url in sitemap_urls:
                enqueue_url(url)
            logging.info(f"Seeded queue with {queue.qsize()} URLs from sitemap (filtered for configured paths).")
            for url in self.config.get("seed_urls", []):
                enqueue_url(url)
            logging.info(f"Queue size is now {queue.qsize()} after adding seed URLs.")

            concurrency = self.config['concurrency']
            max_pages = self.config['max_pages']

            async def worker(name):
                while len(self.visited_urls) < max_pages:
                    try:
                        url = await asyncio.wait_for(queue.get(), timeout=5.0)
                        if url in self.visited_urls:
                            queue.task_done()
                            continue
                        page_data = await self.scrape_page(url)
                        if page_data:
                            self.scraped_data.append(page_data)
                            if 'links' in page_data['content']:
                                for link in page_data['content']['links']:
                                    enqueue_url(link['href'])
                        queue.task_done()
                    except asyncio.TimeoutError:
                        break
                    except asyncio.CancelledError:
                        break
                    except Exception as e:
                        logging.error(f"Worker {name} encountered an error: {e}")
                        if not queue.empty(): queue.task_done()

            workers = [asyncio.create_task(worker(f'worker-{i}')) for i in range(concurrency)]

            while True:
                if queue.empty() and all(w.done() for w in workers):
                    logging.info("All workers finished and queue is empty.")
                    break
                if len(self.visited_urls) >= max_pages:
                    logging.info(f"Max pages limit ({max_pages}) reached. Stopping crawl.")
                    break
                logging.info(f"Visited URLs: {len(self.visited_urls)}/{max_pages}, Queue size: {queue.qsize()}")
                await asyncio.sleep(10)

        finally:
            logging.info("Shutting down workers...")
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

            logging.info(f"Crawling finished. Visited {len(self.visited_urls)} pages.")
            logging.info(f"Found {self.new_or_changed_count} new or changed pages.")
            
            self.save_data()
            self._save_scrape_state()
            await self.cleanup()

    def _clean_and_extract_value(self, text: str, value_type: str) -> Optional[Any]:
        """Utility to clean and extract numerical values from text."""
        if not text:
            return None
        if value_type == 'age_range' and '+' in text:
             numbers = re.findall(r'\d+', text)
             return int(numbers[0]) if numbers else None
        
        numbers = re.findall(r'[\d\.,]+', text)
        if not numbers:
            return None
        try:
            cleaned_number = numbers[0].replace(',', '')
            if value_type == 'price':
                return float(cleaned_number)
            if value_type in ['pieces', 'age_range']:
                return int(float(cleaned_number))
        except (ValueError, IndexError):
            return None
        return None

    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s\.\,\!\?\-\(\)\$\€\£\₹]', '', text)
        return text.strip()

    def _extract_links(self, soup: BeautifulSoup) -> List[Dict[str, str]]:
        """Extract internal links"""
        links = []
        if isinstance(soup, Tag):
            for link in soup.find_all('a', href=True):
                href = link.get('href')
                if href and not href.startswith('#'):
                    links.append({'href': href, 'text': link.get_text(strip=True)})
        return links

    def save_data(self):
        """Save scraped data to a region-specific JSON file."""
        if not self.scraped_data:
            logging.warning("No new or changed data was scraped, so no data files were updated.")
            return
        
        json_path = os.path.join(self.output_dir, 'lego_scraped_data.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.scraped_data, f, indent=2, ensure_ascii=False)
        logging.info(f"Saved {len(self.scraped_data)} new/changed items to {json_path}")

async def main():
    # Note: The config path might need adjustment depending on your directory structure.
    # This assumes a 'config' folder exists at the same level as the script.
    config_file_path = os.path.join(os.path.dirname(__file__), 'config', 'crawler_config.json')
    if not os.path.exists(config_file_path):
        # Fallback for environments where the structure might be flat
        config_file_path = 'crawler_config.json'
        if not os.path.exists(config_file_path):
             logging.critical("Could not find crawler_config.json in standard locations.")
             return

    crawler = LegoWebCrawler(config_path=config_file_path)
    await crawler.crawl_website()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Crawling interrupted by user.")
    except Exception as e:
        logging.critical(f"An unhandled exception occurred: {e}", exc_info=True)
