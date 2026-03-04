import yt_dlp
import os

def download_channel_content(channel_id):
    # Ensure directories exist
    os.makedirs('Raw Dataset/videos', exist_ok=True)
    os.makedirs('Raw Dataset/transcripts', exist_ok=True)

    url = f"https://www.youtube.com/channel/{channel_id}/videos"

    ydl_opts = {
        # 1. Quality: 1080p (or best available below it)
        'format': 'bestvideo[height<=1080]+bestaudio/best[height<=1080]',
        
        # 2 & 7. Transcript: Word-level timestamps via json3 format
        'writeautomaticsub': True,
        'subtitleslangs': ['ml'],
        'subtitlesformat': 'json3',
        
        # 3. Download both video and transcript (handled by writeautomaticsub + format)
        
        # 4. Use download Archive
        'download_archive': 'archive.txt',
        
        # 5. Sleep interval (seconds) to prevent rate limiting
        'sleep_interval': 5,
        
        # 6. Organization: Folders and simple filenames
        'outtmpl': {
            'default': 'Raw Dataset/videos/%(title)s.%(ext)s',
            'subtitle': 'Raw Dataset/transcripts/%(title)s.%(ext)s'
        },
        'restrictfilenames': True,  # Removes spaces and special characters
        
        # Limit to 25 latest videos
        #'playlistend': 25,
        
        # Keep the playlist order (latest first)
        'playlist_items': '51-100',
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            print(f"Starting download for channel: {channel_id}")
            ydl.download([url])
            print("\nDownload complete. Check 'videos' and 'transcripts' folders.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    CHANNEL_ID = "UCCmuiLiixQrOUPbEPflh-ZA"
    download_channel_content(CHANNEL_ID)