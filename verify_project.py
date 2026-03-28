"""
Final Project Verification Script
Checks if all deliverables are ready
"""

import os

print("="*60)
print("CODVEDA INTERNSHIP - FINAL VERIFICATION")
print("="*60)

# Check deliverables
checks = {
    'Dashboard': 'final_complete_dashboard.html',
    'Cleaned Data': 'outputs/cleaned_iris.csv',
    'Plots': 'outputs/plots/sentiment_radar_chart.png',
    'Power BI Data': 'data/powerbi/sentiment_summary.csv',
    'README': 'README.md',
    'Git Repo': '.git/config'
}

all_passed = True
for name, path in checks.items():
    if os.path.exists(path):
        print(f"✅ {name}: Present")
    else:
        print(f"❌ {name}: Missing")
        all_passed = False

print("\n" + "="*60)
if all_passed:
    print("✅ ALL DELIVERABLES READY FOR SUBMISSION!")
    print("\nNext Steps:")
    print("1. Record video demo (2-3 minutes)")
    print("2. Upload to YouTube/LinkedIn")
    print("3. Push to GitHub (if not done)")
    print("4. Post on LinkedIn with hashtags")
    print("5. Submit via Codveda form")
else:
    print("⚠️ Some deliverables missing. Please complete above.")

print("="*60)